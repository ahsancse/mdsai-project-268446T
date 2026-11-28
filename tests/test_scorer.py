import numpy as np
import pytest

from toyrec.config import DATA

pytestmark = pytest.mark.skipif(not (DATA / "products.parquet").exists(), reason="needs processed data")


def test_type_match_moves_matching_products_up():
    from toyrec.catalog import products
    from toyrec.extract.schema import PreferenceForm
    from toyrec.recommend import scorer
    p = products()
    puzzles = np.flatnonzero(p["subcategory"].eq("Puzzles").to_numpy())[:5]
    others = np.flatnonzero(p["subcategory"].eq("Party Supplies").to_numpy())[:5]
    cand = np.concatenate([others, puzzles])            # puzzles start at the bottom
    out = list(scorer.rerank(cand, PreferenceForm(product_type="puzzles")))
    before = np.mean([list(cand).index(i) for i in puzzles])
    after = np.mean([out.index(i) for i in puzzles])
    assert after < before                               # type bonus moves matches up, retrieval still counts
