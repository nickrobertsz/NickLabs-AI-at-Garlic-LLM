---
name: test-writing
description: Write unit tests or regression tests for existing Python, C, C++, Rust or Swift code, or judge whether a test would find a bug.
version: 1.0.0
---
1. List the promises of the function first: normal case, borders, wrong input, and what it must not change. One test per promise.
2. Take expected values from the specification or calculate them by hand. Never run the code and copy its output as the expected value.
3. For each test name one plausible bug that would make it fail. If there is none, drop the test.
4. Borders: empty, one, exactly full, one more than full, last element, repeated element, text that is not ASCII.
5. Test the public function, not its private steps. No sleeps, no network, no fixed port, no order between tests.
6. Use the test framework that the project already uses and give the complete file.
