from pathlib import Path

from app.ingest import load_documents, _load_text


def test_load_text_renvoie_un_document_avec_sa_source(tmp_path):
    fichier = tmp_path / "note.txt"
    fichier.write_text("bonjour", encoding="utf-8")

    docs = _load_text(fichier)

    assert len(docs) == 1
    assert docs[0].page_content == "bonjour"
    assert docs[0].metadata["source"] == str(fichier)


def test_load_documents_ne_garde_que_les_formats_supportes(tmp_path):
    (tmp_path / "a.txt").write_text("texte", encoding="utf-8")
    (tmp_path / "b.md").write_text("# titre", encoding="utf-8")
    (tmp_path / "ignore.json").write_text("{}", encoding="utf-8")

    docs = load_documents(tmp_path)

    noms = {Path(d.metadata["source"]).name for d in docs}
    assert noms == {"a.txt", "b.md"}


def test_load_documents_dossier_vide(tmp_path):
    assert load_documents(tmp_path) == []