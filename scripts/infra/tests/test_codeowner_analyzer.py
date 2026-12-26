import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from codeowner_analyzer import CodeOwnersAnalyzer  # noqa: E402


class HistoryTest(unittest.TestCase):
    def git(self, *args):
        subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True)

    def commit(self, path, contents):
        file = self.repo / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(contents)
        self.git("add", "-A")
        self.git("commit", "-m", "change")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@users.noreply.github.com")
        self.git("config", "commit.gpgsign", "false")
        self.commit("pkg/sub/one.py", "initial")
        self.commit("pkg/sub/two.py", "second")
        with patch("subprocess.run"):
            self.analyzer = CodeOwnersAnalyzer(str(self.repo), min_commits=1)

    def reference(self):
        with patch.object(self.analyzer, "_linear_history", return_value=None):
            return self.analyzer.analyze_all_modules(verbose=False)

    def test_nested_modules_rename_and_multiple_paths_per_commit(self):
        self.git("mv", "pkg/sub/one.py", "pkg/sub/renamed file.py")
        self.commit("pkg/sub/two.py", "another change")
        expected = self.reference()
        with patch.object(
            self.analyzer, "run_git_command", wraps=self.analyzer.run_git_command
        ) as run:
            self.assertEqual(self.analyzer.analyze_all_modules(False), expected)
        self.assertEqual(sum(c.args[0][1] == "log" for c in run.call_args_list), 1)
        self.assertEqual(expected["pkg"]["total_commits"], 2)
        self.commit("pkg/next.py", "new head")
        self.assertEqual(self.analyzer.analyze_all_modules(False), self.reference())

    def test_merge_keeps_path_specific_history_simplification(self):
        self.git("checkout", "-b", "topic")
        self.commit("pkg/sub/one.py", "changed")
        self.git("checkout", "main")
        self.commit("pkg/sub/two.py", "different change")
        self.git("merge", "--no-ff", "-m", "merge", "topic")
        self.assertIsNone(self.analyzer._linear_history("2000-01-01"))
        self.assertEqual(self.analyzer.analyze_all_modules(False), self.reference())

    def test_lookups_deduplicate_addresses_and_preserve_filter_order(self):
        authors = [
            "First <alice@example.org>",
            "Second <bob@example.org>",
            "Alias <ALICE@example.org>",
            "Local <17+carol@users.noreply.github.com>",
            "Missing <unresolved@example.org>",
        ]
        logins = {"alice@example.org": "Alice", "bob@example.org": "Bob"}
        self.analyzer.allowed_users = {"alice", "carol"}
        with patch.object(
            self.analyzer, "lookup_github_username_via_gh_cli", side_effect=logins.get
        ) as resolve:
            self.analyzer._prefetch_usernames(authors)
            self.analyzer._prefetch_usernames(authors)
            accepted = [
                a for a in authors if self.analyzer.should_include_contributor(a)
            ]
            self.assertEqual(accepted, [authors[0], authors[2], authors[3]])
            self.assertEqual(resolve.call_count, 3)
            self.assertIsNone(self.analyzer.get_github_username(authors[4]))
            self.assertEqual(resolve.call_count, 3)
