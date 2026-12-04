"""Only an operator-approved photograph may be delivered.

These pin the gate that the private qualification relies on: a candidate
awaiting review is not downloadable, is not ZIP-able, and reaches `done`
with a delivery URL only through explicit operator approval against the
exact bytes that were reviewed.
"""

import hashlib
import unittest

from api.batch_delivery import approved_entries
from api.school_id_review import CHECKS, approve_reviewed_job, record_uniform_review_candidate


class _Store:
    """Minimal job store with the get/update surface the review path uses."""

    def __init__(self, jobs=None):
        self.jobs = dict(jobs or {})

    def get_job(self, job_id):
        return self.jobs.get(job_id)

    def update_job(self, job_id, **fields):
        self.jobs.setdefault(job_id, {}).update(fields)


def _checklist(status="pass"):
    return {name: {"status": status, "note": "measured"} for name in CHECKS}


class ReviewCandidateTests(unittest.TestCase):
    def setUp(self):
        self.store = _Store()

    def test_candidate_is_exposed_without_a_delivery(self):
        record_uniform_review_candidate(self.store, "j", "outputs/j.png", "student.png")
        job = self.store.get_job("j")
        self.assertEqual(job["status"], "needs_review")
        self.assertEqual(job["output_path"], "")
        self.assertEqual(job["result_url"], "")

    def test_original_filename_is_preserved_on_the_candidate(self):
        record_uniform_review_candidate(self.store, "j", "outputs/j.png", "Priya Sharma.png")
        self.assertEqual(self.store.get_job("j")["original_filename"], "Priya Sharma.png")

    def test_a_cancelled_job_is_not_resurrected_as_a_candidate(self):
        self.store.jobs["j"] = {"status": "cancelled"}
        record_uniform_review_candidate(self.store, "j", "outputs/j.png", "x.png")
        self.assertEqual(self.store.get_job("j")["status"], "cancelled")


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        self.path = Path(tempfile.mkdtemp()) / "candidate.png"
        self.path.write_bytes(b"reviewed-photograph")
        self.digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.store = _Store({"j": {
            "status": "needs_review", "diagnostic_path": str(self.path),
            "school_id_operator_review": True,
        }})

    def _approve(self, **over):
        kwargs = {"checklist": _checklist(), "reviewed_sha256": self.digest,
                  "operator_approval": True}
        kwargs.update(over)
        approve_reviewed_job(self.store, "j", **kwargs)

    def test_explicit_approval_publishes_the_reviewed_photograph(self):
        self._approve()
        job = self.store.get_job("j")
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["output_path"], str(self.path))
        self.assertEqual(job["result_url"], "/api/download/j")
        self.assertIs(job["school_id_review"]["operator_approved"], True)

    def test_approval_is_refused_without_the_explicit_flag(self):
        with self.assertRaises(ValueError):
            self._approve(operator_approval=False)
        self.assertEqual(self.store.get_job("j")["status"], "needs_review")

    def test_unresolved_findings_block_approval(self):
        with self.assertRaises(ValueError):
            self._approve(checklist=_checklist("review_required"))
        self.assertEqual(self.store.get_job("j")["status"], "needs_review")

    def test_an_incomplete_checklist_is_refused(self):
        partial = _checklist()
        partial.pop(CHECKS[0])
        with self.assertRaises(ValueError):
            self._approve(checklist=partial)

    def test_approval_is_bound_to_the_reviewed_bytes(self):
        """Swapping the file after review must invalidate the approval."""
        self.path.write_bytes(b"a-different-photograph")
        with self.assertRaises(ValueError):
            self._approve()
        self.assertEqual(self.store.get_job("j")["status"], "needs_review")

    def test_a_job_not_awaiting_review_cannot_be_approved(self):
        self.store.jobs["j"]["status"] = "processing"
        with self.assertRaises(ValueError):
            self._approve()

    def test_a_delivery_blocked_diagnostic_cannot_be_approved(self):
        self.store.jobs["j"]["school_id_delivery_eligible"] = "false"
        with self.assertRaises(ValueError):
            self._approve()

    def test_accepted_with_note_is_an_acceptable_finding(self):
        """Q01 was accepted this way; the gate must still allow it."""
        self._approve(checklist=_checklist("accepted_with_note"))
        self.assertEqual(self.store.get_job("j")["status"], "done")


class ApprovedOnlyArchiveTests(unittest.TestCase):
    def test_only_done_jobs_with_an_output_enter_the_archive(self):
        store = _Store({
            "approved": {"status": "done", "output_path": "outputs/a.png",
                         "original_filename": "Asha.png"},
            "awaiting": {"status": "needs_review", "output_path": "",
                         "diagnostic_path": "outputs/b.png"},
            "failed": {"status": "failed", "output_path": "outputs/c.png"},
        })
        entries = approved_entries(["approved", "awaiting", "failed"], store.get_job)
        self.assertEqual(entries, [("Asha.png", "outputs/a.png")])

    def test_original_filenames_are_preserved_and_deduplicated(self):
        store = _Store({
            "a": {"status": "done", "output_path": "outputs/a.png", "original_filename": "Ravi.png"},
            "b": {"status": "done", "output_path": "outputs/b.png", "original_filename": "Ravi.png"},
        })
        self.assertEqual([n for n, _ in approved_entries(["a", "b"], store.get_job)],
                         ["Ravi.png", "Ravi_1.png"])

    def test_a_private_qualification_job_never_enters_the_archive(self):
        """qualification_review is not `done`, so it cannot be exported."""
        store = _Store({"q": {"status": "qualification_review", "output_path": "",
                              "result_url": ""}})
        self.assertEqual(approved_entries(["q"], store.get_job), [])


if __name__ == "__main__":
    unittest.main()
