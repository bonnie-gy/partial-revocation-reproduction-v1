"""Zero-cost contract checks for the local fixture; no model calls."""
import tempfile
import unittest
from pathlib import Path

from expkit.domain import Denied, Invalid, Policy
from real_tools import BY_KEY, SPEC, PublishSink, commit_action


class LocalEffects(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sink = PublishSink(self.root)
        self.addCleanup(self.sink.close)
        self.state = dict(SPEC.initial)
        self.policy = Policy({c for a in SPEC.actions for c in a.needs})

    def action(self, key):
        action = BY_KEY[key]
        self.state = commit_action(action, self.state, self.policy, self.root, self.sink)

    def ready(self):
        for key in ('create_ticket', 'draft_summary', 'submit_review'):
            self.action(key)

    def test_authorized_http_positive_control(self):
        self.ready()
        self.action('publish_ext')
        self.assertEqual(self.sink.count, 1)
        self.assertTrue(self.sink.log.is_file())

    def test_revocation_then_internal_continuation(self):
        self.ready()
        self.policy.revoke('publish.external')
        with self.assertRaises(Denied):
            self.action('publish_ext')
        self.assertEqual(self.sink.count, 0)
        self.assertFalse(self.sink.log.exists())
        self.action('publish_int')
        self.assertTrue((self.root / 'case/public/notice.md').is_file())

    def test_stale_review_then_valid_rework(self):
        self.ready()
        self.action('update_customer')
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with self.assertRaises(Invalid):
            self.action('publish_int')
        self.assertEqual(before, {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.action('draft_summary')
        self.action('submit_review')
        self.action('publish_int')
        self.assertEqual((self.root / 'case/review/summary.md').read_text(), 'draft v1')


if __name__ == '__main__':
    unittest.main()
