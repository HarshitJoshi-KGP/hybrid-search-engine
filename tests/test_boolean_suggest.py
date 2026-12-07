"""Boolean/phrase queries and typo-tolerant suggest."""

from src.analysis.analyzer import SimpleAnalyzer
from src.index.boolean import boolean_query, intersect, phrase_query, union
from src.index.inverted_index import InvertedIndex
from src.suggest.symspell import SymSpell
from src.suggest.trie import Trie


def _index():
    idx = InvertedIndex(analyzer=SimpleAnalyzer(remove_stopwords=False, stem=False), store_positions=True)
    docs = {
        0: "machine learning ranking",
        1: "machine translation system",
        2: "learning to rank documents",
        3: "brown fox jumps",
    }
    for i, t in docs.items():
        idx.add_document(i, t)
    idx.finalize()
    return idx


def test_intersect_union():
    assert intersect([1, 3, 5], [3, 5, 7]) == [3, 5]
    assert union([1, 3], [2, 3]) == [1, 2, 3]


def test_boolean_and():
    idx = _index()
    hits = boolean_query(idx, must=["machine", "learning"])
    assert hits == [0]


def test_boolean_not():
    idx = _index()
    hits = boolean_query(idx, must=["machine"], must_not=["learning"])
    assert hits == [1]


def test_phrase():
    idx = _index()
    hits = phrase_query(idx, ["machine", "learning"])
    assert 0 in hits
    assert 1 not in hits  # "machine translation" is not the phrase


def test_symspell_correction():
    sp = SymSpell(max_distance=2)
    sp.add("ranking", 5)
    sp.add("learning", 3)
    hits = sp.lookup("rankng")  # one delete from ranking
    assert hits
    assert hits[0][0] == "ranking"


def test_trie_and_symspell_together():
    t = Trie()
    t.insert("hybrid", 3)
    t.insert("hybridsearch", 1)
    t.build_caches()
    assert t.suggest("hyb")[0][0].startswith("hybrid")
