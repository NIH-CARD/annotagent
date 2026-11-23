import json

import pytest

from annotagent.adapters import pubtator, scilite


def test_parse_tag_uri():
    assert scilite.parse_tag_uri("https://www.uniprot.org/uniprotkb/Q66810/entry") == ("UniProt", "Q66810")
    assert scilite.parse_tag_uri("http://identifiers.org/GO:0007568") == ("GO", "GO:0007568")
    assert scilite.parse_tag_uri("http://purl.obolibrary.org/obo/PATO_0000001") == ("PATO", "PATO:0000001")
    assert scilite.parse_tag_uri("http://linkedlifedata.com/resource/umls/id/C0002395") == ("UMLS", "C0002395")
    assert scilite.parse_tag_uri("http://identifiers.org/dbsnp:rs3115534") == ("dbSNP", "rs3115534")
    assert scilite.parse_tag_uri("https://omim.org/entry/168600") == ("OMIM", "168600")
    assert scilite.parse_tag_uri("https://www.ebi.ac.uk/ols/ontologies/efo/terms?short_form=MONDO_0005041") == (
        "MONDO", "MONDO:0005041")
    assert scilite.parse_tag_uri("http://compbio.charite.de/hpoweb/showterm?id=HP:0003712") == ("HP", "HP:0003712")
    assert scilite.parse_tag_uri("http://browser.ihtsdotools.org/?perspective=full&conceptId1=58236001") == (
        "SCTID", "58236001")
    assert scilite.parse_tag_uri("") == ("", "")
    assert scilite.parse_tag_uri("https://example.org/x/1") == ("example.org", "https://example.org/x/1")


def test_scilite_to_contract(fixtures):
    raw = scilite.load(fixtures / "scilite_sample.tsv")
    valid, rejected = scilite.to_contract(raw, source_version="fixture")
    assert len(raw) == 7  # quoted tab inside a Prefix must not split the row
    assert len(valid) == 6 and len(rejected) == 1
    assert rejected.iloc[0]["PMC ID"] == "bad-id" and "paper_id" in rejected.iloc[0]["_validation_errors"]
    gp2 = valid[valid["span_text"] == "GP2"].iloc[0]
    assert (gp2["entity_type"], gp2["ontology"], gp2["normalized_id"]) == ("gene_protein", "UniProt", "Q66810")
    assert gp2["section"] == "Methods" and gp2["normalized_label"] == "GP2-delta"
    assert gp2["evidence_sentence"] == "data from the GP2 consortium were"
    assert valid.loc[valid["source_entity_type"] == "State", "entity_type"].item() == "other"


def test_scilite_paper_filter(fixtures):
    raw = scilite.load(fixtures / "scilite_sample.tsv", paper_ids={"PMC1000002"})
    assert set(raw["PMC ID"]) == {"PMC1000002"}


def test_pubtator_to_contract(fixtures):
    docs = pubtator.parse_response((fixtures / "pubtator_sample.json").read_text())
    valid, rejected = pubtator.to_contract(docs)
    assert len(valid) == 4 and len(rejected) == 1  # zero-length annotation rejected
    assert set(valid["paper_id"]) == {"PMC1000001"}
    lrrk2 = valid[valid["span_text"] == "LRRK2"].iloc[0]
    assert lrrk2["section"] == "Abstract" and lrrk2["normalized_id"] == "120892" and lrrk2["ontology"] == "NCBIGene"
    assert lrrk2["evidence_sentence"] == "Carriers of LRRK2 G2019S had higher risk."
    variant = valid[valid["entity_type"] == "variant"].iloc[0]
    assert (variant["ontology"], variant["normalized_id"]) == ("dbSNP", "rs34637584")
    disease = valid[valid["entity_type"] == "disease"].iloc[0]
    assert (disease["ontology"], disease["normalized_id"]) == ("MESH", "D010300")


def test_parse_response_json_lines():
    lines = "\n".join(json.dumps({"id": str(i), "passages": []}) for i in range(2))
    assert [pubtator.doc_pmid(d) for d in pubtator.parse_response(lines)] == ["0", "1"]


class _FakeResponse:
    def __init__(self, status, body="", headers=None):
        self.status_code, self.text, self.headers = status, body, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class _FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params, timeout):
        self.calls.append(params)
        return self.responses.pop(0)


def test_pubtator_client_batches_retries_and_caches(tmp_path, fixtures):
    body = (fixtures / "pubtator_sample.json").read_text()
    session = _FakeSession([_FakeResponse(429), _FakeResponse(200, body)])
    client = pubtator.PubTatorClient(cache_root=tmp_path, session=session, max_rps=1000, backoff_seconds=0)
    docs = client.fetch(["38000001", "38000002"])
    assert list(docs) == ["38000001"] and len(session.calls) == 2
    assert (tmp_path / "full" / "38000001.json").exists()
    # Second call: cached PMID is not refetched; only the missing one is requested.
    session.responses = [_FakeResponse(200, json.dumps({"PubTator3": []}))]
    client.fetch(["38000001", "38000002"])
    assert session.calls[-1]["pmids"] == "38000002"


def test_pubtator_batch_size(tmp_path):
    session = _FakeSession([_FakeResponse(200, "[]"), _FakeResponse(200, "[]")])
    client = pubtator.PubTatorClient(cache_root=tmp_path, session=session, max_rps=1000)
    client.fetch([str(i) for i in range(150)])
    assert [len(c["pmids"].split(",")) for c in session.calls] == [100, 50]


@pytest.mark.parametrize("ident,expected", [
    ("-", ("", "")),
    ("CVCL_0023", ("Cellosaurus", "CVCL_0023")),
    ("9606", ("NCBITaxon", "9606")),
])
def test_split_identifier(ident, expected):
    ptype = "Species" if ident == "9606" else "CellLine"
    assert pubtator.split_identifier(ptype, ident) == expected
