import json

from oguztamga import extended as X

ITEMS = [
    {"text": "Orman yangınları yazın Muğla ve Antalya'da çok sık görülür.", "lang": "tur", "source": "tr:1"},
    {"text": "Türkiye'nin başkenti Ankara'dır.", "lang": "tur", "source": "tr:2"},
    {"text": "Қазақстанның астанасы Астана қаласы.", "lang": "kaz", "source": "kk:1"},
    {"text": "Bakı Azərbaycanın paytaxtıdır.", "lang": "azj", "source": "az:1"},
    {"text": "Ашхабад Түркменистанның башкаласы.", "lang": "tat", "source": "tt:1"},
]


def test_translit_new_languages():
    assert X.translit("Җир", "tat") == "cir"
    assert X.translit("Ҡаҙан", "bak") == "qazan"
    assert X.translit("Türkmenistanyň", "tuk") == "türkmenistanyñ"
    assert X.translit("قەشقەر", "uig") == "qeşqer"
    assert X.key("كتاب", "ota") == "ktb" and X.key("kitab", "tur").replace("i", "").replace("a", "") == "ktb"
    assert X.to_cyrillic("astana") == "астана"


def test_hybrid_search_and_answer():
    idx = X.Index(ITEMS)
    hits = idx.search("başkent Ankara", "tur", top=3)
    assert hits[0]["source"] == "tr:2"
    kz = idx.search("Астана астанасы", "kaz", top=2)
    assert kz[0]["source"] == "kk:1"
    dense = lambda texts: [[len(t), t.count("a")] for t in texts]  # noqa: E731
    assert X.Index(ITEMS, dense).search("Ankara", "tur", top=2)
    a = X.answer(idx, "Türkiye başkenti neresi", "tur")
    assert a["status"] == "answered" and "(Kaynak: tr:2)" in a["text"]
    r = X.answer(idx, "kuantum bilgisayar algoritması", "tur", threshold=0.6)
    assert r["status"] == "abstain" and r["text"] == "Yeterli kanıt bulunamadı."
    assert X.rrf([[1, 2, 3], [3, 1, 2]])[0] == 1


def test_folder_index_calibration_api(tmp_path):
    (tmp_path / "notes.txt").write_text("Konya Selçuklu Devleti'nin başkentiydi. Kısa.\nBursa Osmanlı'nın ilk başkenti oldu.\n",
                                        encoding="utf-8")
    idx = X.Index.from_folder(tmp_path, "tur")
    assert [i["source"] for i in idx.items] == ["notes.txt:1", "notes.txt:2"]
    idx.save(tmp_path / "i.json")
    assert len(X.Index.load(tmp_path / "i.json").items) == 2
    rc = X.risk_coverage([0.9, 0.8, 0.4, 0.2], [1, 1, 0, 1])
    assert rc[1]["risk"] == 0.0 and rc[2]["risk"] > 0
    assert X.calibrate([0.9, 0.8, 0.4, 0.2], [1, 1, 0, 1], 0.0)["threshold"] == 0.8
    assert X.RED in X.risk_coverage_svg({"a": rc, "b": rc, "c": rc, "d": rc})
    out = X.handle(idx, {"query": "Osmanlı ilk başkent", "lang": "tur"})
    assert out["status"] == "answered" and out["evidence"][0]["source"] == "notes.txt:2"
    assert "error" in X.handle(idx, {"query": ""})
    json.dumps(out, ensure_ascii=False)
