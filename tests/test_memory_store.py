import unittest

from NL2SQL.memory_store import InMemoryStore


class MemoryStoreTests(unittest.TestCase):
    def test_sessions_are_isolated_and_bounded(self):
        store = InMemoryStore(max_sessions=2)
        first = store.get("first")
        first.add_query_result("q1", "r1")
        store.save("first", first)
        self.assertEqual(store.get("first").query_reports[0]["query"], "q1")
        self.assertEqual(store.get("second").query_reports, [])
        store.get("first")

        store.get("third")
        # "first" was recently accessed; "second" is the LRU entry.
        self.assertEqual(store.get("first").query_reports[0]["report"], "r1")
        self.assertEqual(store.get("second").query_reports, [])

    def test_clear_and_zero_history(self):
        store = InMemoryStore()
        memory = store.get("s")
        memory.add_query_result("q", "r")
        store.save("s", memory)
        self.assertEqual(memory.get_recent_exchanges(0), "")
        store.clear("s")
        self.assertEqual(store.get("s").query_reports, [])

    def test_get_returns_snapshot_and_history_is_bounded(self):
        store = InMemoryStore(max_exchanges=2, max_chars=100)
        memory = store.get("s")
        for index in range(3):
            memory.add_query_result(f"q{index}", f"r{index}")
        store.save("s", memory)
        snapshot = store.get("s")
        snapshot.add_query_result("not-saved", "not-saved")
        persisted = store.get("s")
        self.assertEqual([item["query"] for item in persisted.query_reports], ["q1", "q2"])


if __name__ == "__main__":
    unittest.main()
