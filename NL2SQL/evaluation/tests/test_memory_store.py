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


if __name__ == "__main__":
    unittest.main()
