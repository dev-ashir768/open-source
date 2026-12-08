"""Tests for the text tool-call fallback in agent.py. No Ollama needed.

Run:  python3 -m unittest -v
"""

import unittest

from agent import extract_text_tool_calls


def names(calls):
    return [c["function"]["name"] for c in calls]


class TextToolCallParsingTests(unittest.TestCase):
    def test_plain_json_object(self):
        # Exactly what qwen2.5-coder:3b produced in the first real run.
        calls = extract_text_tool_calls('{"name": "list_directory", "arguments": {"path": "."}}')
        self.assertEqual(names(calls), ["list_directory"])
        self.assertEqual(calls[0]["function"]["arguments"], {"path": "."})

    def test_markdown_fenced_json(self):
        text = 'Let me look.\n```json\n{"name": "read_file", "arguments": {"path": "src/App.tsx"}}\n```'
        self.assertEqual(names(extract_text_tool_calls(text)), ["read_file"])

    def test_qwen_tool_call_tags(self):
        text = '<tool_call>\n{"name": "search_files", "arguments": {"query": "Sidebar"}}\n</tool_call>'
        self.assertEqual(names(extract_text_tool_calls(text)), ["search_files"])

    def test_arguments_given_as_json_string(self):
        text = '{"name": "read_file", "arguments": "{\\"path\\": \\"README.md\\"}"}'
        calls = extract_text_tool_calls(text)
        self.assertEqual(calls[0]["function"]["arguments"], {"path": "README.md"})

    def test_parameters_key_is_accepted(self):
        text = '{"name": "read_file", "parameters": {"path": "README.md"}}'
        calls = extract_text_tool_calls(text)
        self.assertEqual(calls[0]["function"]["arguments"], {"path": "README.md"})

    def test_list_of_calls(self):
        text = '[{"name": "list_directory", "arguments": {"path": "."}}, ' \
               '{"name": "read_file", "arguments": {"path": "package.json"}}]'
        self.assertEqual(names(extract_text_tool_calls(text)), ["list_directory", "read_file"])

    def test_one_call_per_line(self):
        text = 'I will check two things:\n' \
               '{"name": "list_directory", "arguments": {"path": "src"}}\n' \
               '{"name": "read_file", "arguments": {"path": "package.json"}}'
        self.assertEqual(names(extract_text_tool_calls(text)), ["list_directory", "read_file"])

    def test_normal_answer_is_not_a_tool_call(self):
        text = "The Sidebar is in src/components/Sidebar.tsx and its width is fixed at 260px."
        self.assertEqual(extract_text_tool_calls(text), [])

    def test_answer_quoting_unrelated_json_is_not_a_tool_call(self):
        text = 'package.json has {"private": true} at the top.'
        self.assertEqual(extract_text_tool_calls(text), [])

    def test_empty_content(self):
        self.assertEqual(extract_text_tool_calls(""), [])
        self.assertEqual(extract_text_tool_calls(None), [])


if __name__ == "__main__":
    unittest.main()
