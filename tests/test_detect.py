import numpy as np
import pandas as pd

from annotagent.eval import detect
from annotagent.linking import gliner, krissbert

TEXT = ("The Global Parkinson's Genetics Program (GP2) genotyped cases.\n"
        "GP2 is expressed in pancreatic acinar cells. LRRK2 kinase activity was measured. ") * 3


def test_chunk_text_covers_text_with_offsets():
    chunks = gliner.chunk_text(TEXT, max_words=12)
    assert len(chunks) > 1
    for off, c in chunks:
        assert TEXT[off:off + len(c)] == c
    assert "".join(c for _, c in chunks).count("GP2") == TEXT.count("GP2")


def test_label_map_wordings_and_shared_labels():
    a = gliner.label_map("A", gliner.GP2_TYPES)
    assert a["research resource"] == "resource" and "cell type" not in a
    c = gliner.label_map("C", ["sequence_feature", "variant"])
    assert c["mutation"] == "sequence_feature" and c["SNP"] == "variant"
    assert set(gliner.label_map("B", gliner.CRAFT_TYPES).values()) == set(gliner.CRAFT_TYPES)


def _spans(rows):
    return pd.DataFrame(rows, columns=["paper_id", "char_start", "char_end", "entity_type"])


def test_span_scores_overlap_and_exact():
    gold = _spans([("P1", 0, 10, "disease"), ("P1", 20, 25, "disease"), ("P1", 30, 35, "chemical")])
    pred = _spans([("P1", 2, 8, "disease"), ("P1", 20, 25, "disease"), ("P1", 40, 45, "disease"),
                   ("P1", 30, 35, "disease")])  # last one: right place, wrong type
    s = detect.span_scores(gold, pred, ["disease", "chemical"]).set_index("entity_type")
    assert s.loc["disease", "span_r"] == 1.0 and s.loc["disease", "span_p"] == 0.5
    assert s.loc["disease", "exact_r"] == 0.5 and s.loc["chemical", "span_r"] == 0.0
    allrow = detect.micro(s.reset_index())
    assert allrow["span_r"] == 2 / 3 and allrow["n_pred"] == 4


def test_item_scores_gp2():
    gold = pd.DataFrame({"paper_id": ["P1", "P1", "P2"], "span_norm": ["gp2", "early-onset pd", "lrrk2"],
                         "entity_type": ["resource", "disease", "gene_protein"]})
    pred = detect.to_items(pd.DataFrame({"paper_id": ["P1", "P1", "P1", "P2"],
                                         "span_text": ["GP2", "GP2", "onset PD", "LRRK2"],
                                         "entity_type": ["resource", "resource", "disease", "gene_protein"]}))
    s = detect.item_scores(gold, pred, ["resource", "disease", "gene_protein"]).set_index("entity_type")
    assert s.loc["resource", ["item_p", "item_r"]].tolist() == [1.0, 1.0]
    assert s.loc["disease", "item_r"] == 0.0 and s.loc["disease", "overlap_r"] == 1.0
    assert detect.micro(s.reset_index())["item_r"] == 2 / 3


def test_sweep_select_apply_uses_dev_choice():
    gold = _spans([("P1", 0, 5, "disease"), ("P1", 10, 15, "chemical")])
    runs = {
        ("m", "A"): pd.DataFrame({"paper_id": ["P1", "P1"], "char_start": [0, 50], "char_end": [5, 55],
                                  "entity_type": ["disease", "disease"], "score": [0.9, 0.2]}),
        ("m", "B"): pd.DataFrame({"paper_id": ["P1"], "char_start": [10], "char_end": [15],
                                  "entity_type": ["chemical"], "score": [0.35]}),
    }
    types = ["disease", "chemical"]
    score = lambda p: detect.span_scores(gold, p, types).assign(f1=lambda d: d.span_f1)  # noqa: E731
    sel = detect.select(detect.sweep(runs, score, types))
    per = sel[sel.config == "per_type"].set_index("entity_type")
    assert per.loc["disease", "wording"] == "A" and per.loc["disease", "threshold"] == 0.3
    assert per.loc["chemical", "wording"] == "B" and per.loc["chemical", "threshold"] == 0.1
    chosen = detect.apply(runs, sel, "m", "per_type")
    assert sorted(chosen["entity_type"]) == ["chemical", "disease"]
    assert detect.gp2_dev_papers(["P3", "P1", "P2"], n=2) == detect.gp2_dev_papers(["P1", "P2", "P3"], n=2)


def test_krissbert_prototypes_and_rerank():
    assert krissbert.split_context("GP2", "the GP2 consortium") == ("the ", " consortium")
    assert krissbert.split_context("gp2", "the GP2 consortium") == ("the ", " consortium")
    assert krissbert.split_context("x", "no match") == ("", "")
    names = pd.DataFrame({"curie": ["C:1", "C:1", "C:1", "C:2"], "name": ["alpha", "a1", "alfa", "beta"],
                          "scope": ["related", "label", "exact", "label"]})
    np_ = krissbert.name_prototypes({"C:1", "C:2"}, names, max_names=2)
    assert np_[np_.curie == "C:1"]["mention"].tolist() == ["a1", "alfa"]
    task = pd.DataFrame({"span_text": ["x"] * 5, "context": [f"x in sentence {i}" for i in range(5)],
                         "gold_ids": ["C:1"] * 4 + ["C:1;C:2"]})
    tp = krissbert.task_prototypes(task, cap=3)
    assert (tp.curie == "C:1").sum() == 3 and (tp.curie == "C:2").sum() == 1
    cands = pd.DataFrame({"mention_id": ["m1", "m1", "m1"], "rank": ["1", "2", "3"], "curie": ["C:1", "C:2", "C:3"]})
    protos = np.array([[1.0, 0.0], [0.0, 1.0]])
    preds = krissbert.rerank(pd.DataFrame({"mention_id": ["m1", "m2"]}), cands, {"m1": np.array([0.1, 0.99])},
                             ["C:1", "C:2"], protos, "krissbert_names")
    assert preds["curie"].tolist() == ["C:2", "C:1", "C:3"] and preds["rank"].tolist() == [1, 2, 3]


class _FakeGliner:
    """Stand-in for GLiNER.inference: tags every 'GP2' in each passage with the first label."""

    def inference(self, texts, labels, threshold, batch_size, flat_ner):
        out = []
        for t in texts:
            i = t.find("GP2")
            out.append([{"start": i, "end": i + 3, "text": "GP2", "label": labels[0], "score": 0.9}] if i >= 0 else [])
        return out


def test_gliner_detect_maps_to_document_offsets():
    det = gliner.detect(_FakeGliner(), {"P1": TEXT}, {"research resource": "resource"}, max_words=12)
    assert len(det) > 0 and set(det["entity_type"]) == {"resource"}
    assert all(TEXT[s:e] == "GP2" for s, e in zip(det["char_start"], det["char_end"]))


class _FakeTok:
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def encode(self, s, add_special_tokens=False):
        return [10] * len(s.split())


def test_krissbert_ids_balance_context():
    enc = krissbert.Encoder.__new__(krissbert.Encoder)
    enc.tok, enc.max_length, enc.ent = _FakeTok(), 16, [7, 8]
    ids = enc._ids("a " * 30, "GP2", "b " * 30)
    assert len(ids) == 16 and ids[0] == 1 and ids[-1] == 2
    m = ids.index(7)
    assert ids[m + 2] == 8 and abs((m - 1) - (len(ids) - 2 - (m + 2))) <= 1  # mention centred
    short = enc._ids("", "GP2", "b " * 30)
    assert short[1] == 7 and len(short) == 16  # unused left room goes to the right context


def test_stage_dispatch_without_model_key(monkeypatch):
    from annotagent.linking import stages

    seen = []
    monkeypatch.setattr(stages, "run_gliner", lambda cfg: seen.append(cfg["stage"]))
    monkeypatch.setattr(stages, "run_krissbert", lambda cfg: seen.append(cfg["stage"]))
    stages.run({"stage": "gliner", "models": ["m"]})  # GLiNER configs list `models`, no `model`
    stages.run({"stage": "krissbert", "model": "k"})
    assert seen == ["gliner", "krissbert"]


def test_macro_counts_missing_types_as_zero():
    s = pd.DataFrame([{"entity_type": "disease", "span_p": 1.0, "span_r": 0.5, "span_f1": 2 / 3}])
    m = detect.macro(s, ["disease", "chemical"])
    assert m["entity_type"] == "MACRO" and m["span_r"] == 0.25 and m["span_f1"] == 1 / 3


def test_span_and_item_gain_over_tools():
    gold = _spans([("P1", 0, 5, "disease"), ("P1", 10, 15, "disease"), ("P1", 20, 25, "disease")])
    tools = _spans([("P1", 0, 5, "disease")])
    det = _spans([("P1", 1, 4, "disease"), ("P1", 10, 15, "disease"), ("P1", 40, 45, "disease")])
    g = detect.span_gain(gold, tools, det, ["disease"]).iloc[0]
    assert g.tools_r == 1 / 3 and g.union_r == 2 / 3 and abs(g.gain - 1 / 3) < 1e-9
    assert g.n_added == 2 and g.added_p == 0.5          # (10,15) is right, (40,45) is not; (1,4) is not "added"
    items = lambda rows: pd.DataFrame(rows, columns=["paper_id", "span_norm", "entity_type"])  # noqa: E731
    gi = detect.item_gain(items([("P1", "pd", "disease"), ("P1", "eopd", "disease")]),
                          items([("P1", "pd", "disease")]),
                          items([("P1", "pd", "disease"), ("P1", "eopd", "disease"), ("P1", "x", "disease")]),
                          ["disease"]).iloc[0]
    assert gi.tools_r == 0.5 and gi.union_r == 1.0 and gi.n_added == 2 and gi.added_p == 0.5


def test_detector_descriptions_and_hunflair_mapping():
    from annotagent.linking import detectors
    for variant in detectors.DESCRIPTIONS.values():
        for corpus_types in detect.SCORE_TYPES.values():
            assert set(corpus_types) <= set(variant)
    assert detectors.hunflair2_map("Gene") == "gene_protein" and detectors.hunflair2_map("CellLine") == "cell_model"
    assert detectors.hunflair2_map("Species") == "organism" and detectors.hunflair2_map("Weird") is None


def test_run_hunflair2_offsets_with_fake_flair(monkeypatch):
    import sys
    import types as pytypes
    from annotagent.linking import detectors

    class Label:
        def __init__(self, v):
            self.value, self.score = v, 0.9

    class Span:
        def __init__(self, text, start, tag):
            self.text, self.start_position, self.end_position, self._l = text, start, start + len(text), Label(tag)

        def get_label(self):
            return self._l

    class Sentence:
        def __init__(self, text):
            self.text = text

        def get_spans(self):
            i = self.text.find("LRRK2")
            return [Span("LRRK2", i, "Gene"), Span("Foo", 0, "Weird")] if i >= 0 else []

    class Tagger:
        def predict(self, sentences, mini_batch_size):
            pass

    flair = pytypes.ModuleType("flair")
    data, nn = pytypes.ModuleType("flair.data"), pytypes.ModuleType("flair.nn")
    data.Sentence, nn.Classifier = Sentence, type("C", (), {"load": staticmethod(lambda name: Tagger())})
    monkeypatch.setitem(sys.modules, "flair", flair)
    monkeypatch.setitem(sys.modules, "flair.data", data)
    monkeypatch.setitem(sys.modules, "flair.nn", nn)
    det = detectors.run_hunflair2({"P1": TEXT}, ["gene_protein"], max_words=12)
    assert len(det) == TEXT.count("LRRK2") and set(det.entity_type) == {"gene_protein"}
    assert all(TEXT[s:e] == "LRRK2" for s, e in zip(det.char_start, det.char_end))


def test_aioner_roundtrip_offsets(tmp_path):
    from annotagent.linking import detectors

    texts = {"P1": "LRRK2 kinase\nin Parkinson disease patients.", "P2": "GP2 cohort."}
    inp = tmp_path / "in.txt"
    assert detectors.write_aioner_input(texts, inp, max_words=200) == 2
    head = inp.read_text().split("\n\n")[0].split("\n")
    assert head[0] == "P1__0|t|" and "\n" not in head[1][len("P1__0|a|"):]
    # AIONER tags " " + abstract, so offsets are shifted by one
    out = tmp_path / "out.txt"
    out.write_text("P1__0|t|\nP1__0|a|x\nP1__0\t1\t6\tLRRK2\tGene\nP1__0\t17\t34\tParkinson disease\tDisease\n"
                   "P1__0\t1\t6\tLRRK2\tUnknown\n\n")
    det = detectors.read_aioner_output(out, texts, ["gene_protein", "disease"])
    assert det[["span_text", "entity_type"]].values.tolist() == [["LRRK2", "gene_protein"],
                                                                  ["Parkinson disease", "disease"]]


def test_scispacy_mappings_use_known_types():
    from annotagent.eval.detect import SCORE_TYPES
    from annotagent.linking import detectors

    known = set(SCORE_TYPES["craft"]) | set(SCORE_TYPES["gp2_full"]) | {"go"}
    for mapping in detectors.SCISPACY_TYPES.values():
        assert set(mapping.values()) <= known
    assert set(detectors.AIONER_TYPES.values()) <= known


def test_vaner2_output_and_mapping(tmp_path):
    from annotagent.linking import detectors

    assert detectors.vaner2_map("CellLine") == "cell_model" and detectors.vaner2_map("Gene") == "gene_protein"
    assert detectors.vaner2_map("SNP") == "variant" and detectors.vaner2_map("Weird") is None
    assert detectors.vaner2_map("Anatomy") == "anatomy" and detectors.vaner2_map("CellType") == "cell_type"
    texts = {"P1": "LRRK2 kinase in PD."}
    out = tmp_path / "craft.pubtator"
    out.write_text("P1__0|t|\nP1__0|a|LRRK2 kinase in PD.\nP1__0\t1\t6\tLRRK2\tGene\tNone\t0.93\n"
                   "P1__0\t17\t19\tPD\tDisease\tNone\ttensor(0.81)\n\n")
    det = detectors.read_vaner2_output(out, texts, ["gene_protein", "disease"])
    assert det[["span_text", "entity_type", "score"]].values.tolist() == [["LRRK2", "gene_protein", 0.93],
                                                                           ["PD", "disease", 0.81]]


def test_spans_from_strings_word_boundaries():
    from annotagent.linking import detectors

    text = "GP2 and LRRK2; LRRK2 kinase. Not LRRK20. Parkinson's disease."
    rows = detectors.spans_from_strings(text, "P1", [{"text": "LRRK2", "type": "gene_protein"},
                                                     {"text": "LRRK2", "type": "gene_protein"},
                                                     {"text": "Parkinson's disease", "type": "disease"},
                                                     {"text": "x", "type": "resource"}], ["gene_protein", "disease"])
    assert [(r["char_start"], r["span_text"]) for r in rows] == [(8, "LRRK2"), (15, "LRRK2"),
                                                                  (41, "Parkinson's disease")]


def test_llm_detect_parse_salvages_cut_off_json():
    from annotagent.linking.llm_detect import parse_entities

    full = '{"entities": [{"text": "GP2", "type": "gene_protein"}]}'
    assert parse_entities(full) == ([{"text": "GP2", "type": "gene_protein"}], True)
    cut = '{"entities": [{"text": "LRRK2", "type": "gene_protein"}, {"text": "Parkinson\\u0027s disease", "type": "disease"}, {"text": "PIN'
    ents, complete = parse_entities(cut)
    assert not complete
    assert ents == [{"text": "LRRK2", "type": "gene_protein"}, {"text": "Parkinson's disease", "type": "disease"}]


def test_llm_detect_parse_grouped_and_cut_off():
    from annotagent.linking.llm_detect import grouped_schema, parse_entities

    assert grouped_schema("gp2_full")["required"][0] == "gene_protein"
    full = '{"gene_protein":["GP2","LRRK2"],"disease":["PD"]}'
    ents, complete = parse_entities(full)
    assert complete and {"text": "PD", "type": "disease"} in ents and len(ents) == 3
    cut = '{"gene_protein":["LRRK2","GBA1"],"disease":["Parkinson\\u0027s disease","early-on'
    ents, complete = parse_entities(cut)
    assert not complete
    assert ents == [{"text": "LRRK2", "type": "gene_protein"}, {"text": "GBA1", "type": "gene_protein"},
                    {"text": "Parkinson's disease", "type": "disease"}]


def test_llm_detect_passage_spans_stay_inside_their_passage():
    from annotagent.linking.gliner import chunk_text
    from annotagent.linking.llm_detect import passage_spans, system_prompt

    text = "GP2 genotypes PD cases. LRRK2 is studied.\nThe GP2 program shares data. PD is common."
    units = chunk_text(text, max_words=6)
    assert len(units) > 1
    # the model names GP2 as a resource only in the passage that mentions the program; PD in every passage
    answers = [[{"text": "PD", "type": "disease"}] + ([{"text": "GP2", "type": "resource"}] if "program" in u else [])
               for _, u in units]
    rows = passage_spans(text, "P1", units, answers, ["disease", "resource"])
    gp2 = [r for r in rows if r["span_text"] == "GP2"]
    assert len(gp2) == 1 and text[gp2[0]["char_start"]:gp2[0]["char_end"]] == "GP2" and gp2[0]["char_start"] > 0
    assert sum(r["span_text"] == "PD" for r in rows) == 2
    assert "one passage" in system_prompt("gp2_full", passage=True) and "one scientific article" in system_prompt("gp2_full")
