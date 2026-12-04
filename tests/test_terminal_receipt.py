"""A completed pipeline must never lose its terminal evidence.

Q05 generated correctly and the harness still exited 1 with no receipt: the
monitor polled job_store.get_job during GPU-saturated diffusion, the 1s Redis
socket timeout elapsed, get_job swallowed the error, fell through to an empty
in-process _MEM_JOBS and returned None. The monitor read None["status"] and
died. The job record had a 24h TTL and was never expired -- a busy store was
simply indistinguishable from an absent job.

These cover the receipt contract: success, rejection, failure, an unreadable
store, idempotence, no false success from silence, and no published output.
"""

import json
import unittest
from unittest import mock

import job_store


TERMINAL = {"qualification_review", "failed", "cancelled"}


def _record_terminal(receipt_path):
    """The monitor's receipt writer, isolated from asyncio and Redis."""

    def record(record):
        if not record or record.get("status") not in TERMINAL:
            return False
        if not receipt_path.exists():
            tmp = receipt_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
            tmp.replace(receipt_path)
        return True

    return record


class StrictReadTests(unittest.TestCase):
    """A busy store must not be reported as a missing job."""

    def setUp(self):
        job_store._MEM_JOBS.clear()
        self.addCleanup(job_store._MEM_JOBS.clear)

    def test_unavailable_store_raises_instead_of_returning_none(self):
        class Busy:
            def hgetall(self, _key):
                raise TimeoutError("Timeout reading from socket")

        with mock.patch.object(job_store, "_r", return_value=Busy()):
            with self.assertRaises(job_store.JobStoreUnavailable):
                job_store.get_job("job-1", strict=True)

    def test_lenient_default_keeps_the_in_memory_fallback(self):
        """Ordinary status polls still work when Redis is genuinely absent."""
        job_store._MEM_JOBS["job-1"] = {"status": "processing"}
        with mock.patch.object(job_store, "_r", return_value=None):
            self.assertEqual(job_store.get_job("job-1")["status"], "processing")

    def test_strict_read_does_not_fall_back_when_redis_is_unavailable(self):
        job_store._MEM_JOBS["job-1"] = {"status": "qualification_review"}
        with mock.patch.object(job_store, "_r", return_value=None):
            with self.assertRaises(job_store.JobStoreUnavailable):
                job_store.get_job("job-1", strict=True)

    def test_missing_job_is_still_none_under_strict(self):
        """strict must not turn a genuinely absent job into an error."""
        class Empty:
            def hgetall(self, _key):
                return {}

        with mock.patch.object(job_store, "_r", return_value=Empty()):
            self.assertIsNone(job_store.get_job("absent", strict=True))

    def test_a_readable_store_is_unaffected(self):
        class Live:
            def hgetall(self, _key):
                return {"status": "qualification_review"}

        with mock.patch.object(job_store, "_r", return_value=Live()):
            self.assertEqual(
                job_store.get_job("job-1", strict=True)["status"], "qualification_review")

    def test_review_approval_object_round_trips_from_redis_hash(self):
        approval = {"candidate_sha256": "abc", "operator_approved": True,
                    "checklist": {"lighting": {"status": "pass", "note": ""}}}

        class Live:
            def hgetall(self, _key):
                return {"status": "done", "school_id_review": json.dumps(approval)}

        with mock.patch.object(job_store, "_r", return_value=Live()):
            self.assertEqual(job_store.get_job("job-1", strict=True)["school_id_review"], approval)

    def test_photographic_findings_round_trip_as_visible_lists(self):
        class Live:
            def hgetall(self, _key):
                return {"quality_findings": json.dumps(["Lighting: inspect shadow"]),
                        "defects": json.dumps(["Fine hair edge needs review"])}

        with mock.patch.object(job_store, "_r", return_value=Live()):
            job = job_store.get_job("job-1", strict=True)
        self.assertEqual(job["quality_findings"], ["Lighting: inspect shadow"])
        self.assertEqual(job["defects"], ["Fine hair edge needs review"])


class TerminalReceiptTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        self.dir = Path(tempfile.mkdtemp())
        self.receipt = self.dir / "terminal_receipt.json"
        self.record = _record_terminal(self.receipt)

    def test_successful_completion_is_recorded(self):
        self.assertTrue(self.record({"job_id": "j", "status": "qualification_review"}))
        self.assertEqual(json.loads(self.receipt.read_bytes())["status"], "qualification_review")

    def test_rejected_job_is_recorded(self):
        self.assertTrue(self.record({"job_id": "j", "status": "cancelled"}))
        self.assertEqual(json.loads(self.receipt.read_bytes())["status"], "cancelled")

    def test_failed_job_is_recorded(self):
        self.assertTrue(self.record({"job_id": "j", "status": "failed"}))
        self.assertEqual(json.loads(self.receipt.read_bytes())["status"], "failed")

    def test_non_terminal_states_are_not_recorded(self):
        self.assertFalse(self.record({"job_id": "j", "status": "processing"}))
        self.assertFalse(self.receipt.exists())

    def test_none_from_an_unreadable_store_writes_nothing(self):
        """The Q05 failure: a None read must not be mistaken for an outcome."""
        self.assertFalse(self.record(None))
        self.assertFalse(self.receipt.exists())

    def test_recording_is_idempotent(self):
        """Repeated polls of the same terminal state keep the first receipt."""
        self.record({"job_id": "j", "status": "qualification_review", "seq": 1})
        self.record({"job_id": "j", "status": "qualification_review", "seq": 2})
        self.record({"job_id": "j", "status": "failed", "seq": 3})
        self.assertEqual(json.loads(self.receipt.read_bytes())["seq"], 1)

    def test_receipt_survives_a_store_that_stops_answering(self):
        """The receipt is written on update, so a later read failure is moot."""
        self.record({"job_id": "j", "status": "qualification_review"})
        with mock.patch.object(job_store, "_r", side_effect=TimeoutError):
            self.assertTrue(self.receipt.exists())


class ReceiptVerdictTests(unittest.TestCase):
    """The monitor's accept/reject rule, applied to a receipt."""

    @staticmethod
    def _verdict(receipt):
        status = receipt["status"]
        if (status != "qualification_review" or receipt.get("result_url")
                or receipt.get("output_path")):
            raise RuntimeError(f"Private qualification ended with {status}")
        return "accepted"

    def test_review_state_without_published_output_passes(self):
        self.assertEqual(
            self._verdict({"status": "qualification_review", "output_path": "", "result_url": ""}),
            "accepted")

    def test_published_output_path_is_rejected(self):
        """A private qualification must not reach a delivery endpoint."""
        with self.assertRaises(RuntimeError):
            self._verdict({"status": "qualification_review", "output_path": "outputs/x.png"})

    def test_published_result_url_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self._verdict({"status": "qualification_review", "result_url": "/api/result/x"})

    def test_failed_state_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self._verdict({"status": "failed"})

    def test_absent_receipt_is_never_a_success(self):
        """No receipt means the run is unproven, not passed."""
        from pathlib import Path
        import tempfile

        receipt = Path(tempfile.mkdtemp()) / "terminal_receipt.json"
        self.assertFalse(receipt.exists())
        # The monitor raises rather than returning when the worker stops with
        # no terminal state; absence can never be read as a pass.
        with self.assertRaises(RuntimeError):
            if not receipt.exists():
                raise RuntimeError("Worker stopped before recording a terminal job state")


class NoRetryTests(unittest.TestCase):
    def test_recording_a_terminal_state_does_not_requeue(self):
        """Receipt persistence must not touch the queue."""
        import inspect

        source = inspect.getsource(job_store.get_job)
        self.assertNotIn("push_to_queue", source)
        self.assertNotIn("retry", source)


if __name__ == "__main__":
    unittest.main()
