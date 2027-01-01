"""The references that ``lisatools_citations`` prints can be found by whoever wants to cite them."""

import contextlib
import io
import unittest

import yaml

from lisatools.cmd.citations import main
from lisatools.utils.citations import REFERENCE, _locate_citation_cff, get_citation_registry

#: The fields of the Citation File Format 1.2.0 that the file uses. With any other name in it,
#: GitHub shows no citation and Zenodo refuses the release. https://citation-file-format.github.io
FIELDS = {"type", "title", "authors", "year", "journal", "doi", "abbreviation", "identifiers", "notes"}


def printed(*modules):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(list(modules))
    return code, out.getvalue()


class CitationsTest(unittest.TestCase):
    def test_every_reference_is_published(self):
        for ref in get_citation_registry().all():
            with self.subTest(ref.key):
                self.assertTrue(ref.doi or ref.arxiv)
                self.assertNotIn("placeholder", ref.note.lower())

    def test_the_names_and_the_file_agree(self):
        keys = {ref.key for ref in get_citation_registry().all()}
        self.assertEqual(keys, {name.value for name in REFERENCE})

    def test_the_file_uses_fields_that_exist(self):
        with open(_locate_citation_cff()) as f:
            references = yaml.safe_load(f)["references"]
        for ref in references:
            self.assertLessEqual(set(ref), FIELDS)

    def test_the_response(self):
        code, text = printed("lisatools.response")
        self.assertEqual(code, 0)
        self.assertIn("2204.06633", text)
        self.assertIn("10.5281/zenodo.10930979", text)
        self.assertNotIn("TODO", text)


if __name__ == "__main__":
    unittest.main()
