import io
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from failover import FailoverRouter, aggregate, logical_turn
from replay import COUNTERS, KV_USAGE, WAITING


class FailoverTest(unittest.TestCase):
    replicas = ("http://localhost:8120", "http://localhost:8121")

    def test_interrupted_stream_client_retry(self):
        responses = []
        for i, body in enumerate(
            (
                b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n',
                b'data: {"choices":[{"delta":{"content":"whole"},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1}}\n\ndata: [DONE]\n\n',
            )
        ):
            response = io.BytesIO(body)
            response.headers = {"X-Replica": self.replicas[1 - i]}
            responses.append(response)
        route = SimpleNamespace(dispatch={}, replicas=self.replicas)
        with patch("replay.request", side_effect=responses) as calls:
            result, answer = logical_turn(
                self.replicas[0],
                [{"role": "user", "content": "history"}],
                "s",
                2,
                threading.Event(),
                route,
                None,
            )
        self.assertEqual(answer, "whole")
        self.assertTrue(result["attempts"][0]["error"])
        self.assertIsNone(result["error"])
        self.assertEqual(len(calls.call_args_list), 2)
        self.assertEqual(calls.call_args_list[0].args, calls.call_args_list[1].args)

    def test_fifo(self):
        route = FailoverRouter.__new__(FailoverRouter)
        with patch("router.ThreadingHTTPServer.__init__", return_value=None):
            route.__init__(8122, self.replicas, 2)
        headers = {"x-attempt": "1", "x-request-id": "r"}
        for session in ("a", "b", "c", "d"):
            route.order(session, headers)
        route.mark_down()

        def admit(session):
            route.order(session, headers)

        threads = []
        for i, session in enumerate(("b", "d"), 1):
            thread = threading.Thread(target=admit, args=(session,))
            thread.start()
            threads.append(thread)
            for _ in range(200):
                with route.changed:
                    if len(route.queue) == i:
                        break
                threading.Event().wait(0.005)
        route.finish("a")
        threads[0].join(2)
        self.assertEqual(route.held, {"b", "c"})
        route.order("b", headers)
        self.assertEqual(len(route.waits), 1)
        route.finish("b")
        threads[1].join(2)
        self.assertEqual(route.held, {"c", "d"})
        self.assertEqual(route.peak_held, 2)
        self.assertEqual(route.peak, 2)

    def test_sample_boundary_and_latencies(self):
        survivor, victim = self.replicas
        route = SimpleNamespace(
            replicas=self.replicas, original={"s": victim}, down=2.1, peak=0, peak_held=1, waits={}
        )
        attempts = [
            {"replica": victim, "start_monotonic": 1, "error": "failed"},
            {"replica": survivor, "start_monotonic": 2.2, "dispatch_monotonic": 3, "error": None},
        ]
        row = dict(
            **attempts[-1],
            turn=2,
            attempts=attempts,
            session="s",
            ttft_seconds=1,
            prompt_tokens=3100,
            cached_tokens=2000,
        )
        samples = [
            [
                {"replica": r, "monotonic": t, "metrics": {COUNTERS[0]: t, KV_USAGE: 0.4, WAITING: 0}}
                for r in self.replicas
            ]
            for t in (1, 3)
        ]
        samples[-1][-1].pop("metrics")
        f = aggregate([row], samples, route, SimpleNamespace(sent=2))
        self.assertEqual(f["survivor_preemptions"], 2)
        self.assertEqual(f["detect_time_s"], 1)
        self.assertAlmostEqual(f["first_success_by_moved_session"]["s"]["dispatch_to_token_s"], 0.2)
