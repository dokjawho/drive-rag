import shutil

import pytest

from tests.conftest import SAMPLE, sync, wait_for


def docs(client):
    return {d["file_name"]: d for d in client.get("/documents").json()}


def test_first_sync_handles_every_kind_of_file(client, drive):
    report = sync(client)
    d = docs(client)
    assert len(report["added"]) == (11 if shutil.which("tesseract") else 10)
    assert d["Board_Minutes_Locked.pdf"]["reason"] == "password protected"
    assert d["Empty_Notes.txt"]["reason"] == "empty file"
    assert d["Office_Photo.png"]["status"] == "skipped"
    assert d["Corrupt_Report.pdf"]["status"] == "failed"
    assert d["Refund_Policy_2024.pdf"]["state"] == "archived"
    assert d["Copy of security steps FINAL(2).txt"]["state"] == "duplicate"
    # Google Docs were exported, the image was never downloaded
    assert any("/export" in r for r in drive.requests)
    assert drive.find("Office_Photo.png") not in " ".join(drive.downloads())


def test_restricted_folder_is_never_downloaded(client, drive):
    report = sync(client)
    assert report["excluded"] == 1
    assert "Leadership" not in str(report) + str(docs(client))
    assert drive.find("Leadership_Compensation.txt") not in " ".join(drive.downloads())


def test_second_sync_does_no_work(client, drive, embedder):
    sync(client)
    drive.requests.clear()
    embedder.encoded = 0
    report = sync(client)
    assert report["unchanged"] == 15 and not report["added"] and not report["updated"]
    assert not drive.downloads() and embedder.encoded == 0


def test_edit_rename_delete(client, drive, llm):
    """The three steps of sync_changes/INSTRUCTIONS.txt."""
    sync(client)
    llm.reply = "x [1]"
    client.post("/ask", json={"query": "What is our refund policy?"})
    assert "within 14 days" in llm.last_prompt

    drive.edit("Refund_Policy.pdf", (SAMPLE / "sync_changes/Refund_Policy.pdf").read_bytes())
    drive.rename("IT_Security_SOP.txt", "SOP-SEC-014.txt")
    drive.trash("Leave_Policy")
    drive.requests.clear()
    report = sync(client)
    assert report["updated"] == ["Policies/Refund_Policy.pdf"]
    assert report["renamed"] == ["SOPs/IT_Security_SOP.txt -> SOPs/SOP-SEC-014.txt"]
    assert report["deleted"] == ["Leave_Policy"]
    assert len(drive.downloads()) == 1  # only the edited file

    r = client.post("/ask", json={"query": "What is our refund policy?"}).json()
    assert r["cached"] is False
    assert "within 10 days" in llm.last_prompt and "within 14 days" not in llm.last_prompt
    r = client.post("/ask", json={"query": "What should I do if I lose my laptop?"}).json()
    assert r["sources"] == ["SOP-SEC-014.txt"]
    client.post("/ask", json={"query": "How many earned leaves does an intern get?"})
    assert "Leave_Policy" not in llm.requests[-1]["messages"][1]["content"]


def test_copy_takes_over_when_the_original_is_deleted(client, drive):
    sync(client)
    drive.trash("IT_Security_SOP.txt")
    drive.items[drive.find("Copy of security steps FINAL(2).txt")]["parent"] = drive.folder("SOPs")
    sync(client)
    assert docs(client)["Copy of security steps FINAL(2).txt"]["state"] == "current"


def test_older_version_of_the_same_policy_is_superseded(client, drive):
    drive.items[drive.find("Refund_Policy_2024.pdf")]["parent"] = drive.folder("Policies")
    sync(client)
    d = docs(client)
    assert d["Refund_Policy_2024.pdf"]["state"] == "superseded"
    assert d["Refund_Policy.pdf"]["state"] == "current"


def test_file_moved_to_restricted_leaves_the_index(client, drive, tmp_path):
    sync(client)
    fid = drive.find("Supplier_Email.txt")
    assert (tmp_path / "data/files" / fid).exists()
    drive.items[fid]["parent"] = drive.folder("Restricted")
    assert sync(client)["deleted"] == ["Supplier_Email.txt"]
    assert not (tmp_path / "data/files" / fid).exists()


def test_failed_listing_deletes_nothing(client, drive):
    sync(client)
    before = len(docs(client))
    drive.fail_next = [(500, "{}")] * 3
    r = client.post("/sync-drive?wait=true")
    assert r.status_code == 502 and "500" in r.json()["error"]
    assert len(docs(client)) == before


def test_rate_limit_is_retried(client, drive):
    drive.fail_next = [(403, '{"error":{"message":"slow down","errors":[{"reason":"userRateLimitExceeded"}]}}'), (429, "{}")]
    assert sync(client)["added"]


def test_unreachable_file_keeps_old_text_and_is_retried(client, drive, monkeypatch):
    from connectors.google_drive import GoogleDriveConnector
    sync(client)
    drive.edit("Supplier_Email.txt", b"Deliveries arrive on Monday.")
    real = GoogleDriveConnector.download
    monkeypatch.setattr(GoogleDriveConnector, "download", lambda *a: (_ for _ in ()).throw(OSError("connection reset")))
    assert sync(client)["failed"][0]["file"] == "Edge_Cases/Supplier_Email.txt"
    assert docs(client)["Supplier_Email.txt"]["status"] == "indexed"
    monkeypatch.setattr(GoogleDriveConnector, "download", real)
    assert sync(client)["updated"] == ["Edge_Cases/Supplier_Email.txt"]


def test_background_job_and_parallel_requests(client):
    first = client.post("/sync-drive")
    assert first.status_code == 202
    second = client.post("/sync-drive").json()
    assert second["job_id"] == first.json()["job_id"]
    assert wait_for(client, first.json()["job_id"])["status"] == "done"
    assert client.get("/sync-drive/nope").status_code == 404


def test_index_survives_restart_and_settings_change_rebuilds(make_client, llm):
    sync(make_client())
    llm.reply = "14 days [1]"
    again = make_client()
    assert again.post("/ask", json={"query": "What is our refund policy?"}).json()["sources"] == ["Refund_Policy.pdf"]
    changed = make_client(chunk_max_tokens=90)
    assert changed.get("/health").json()["chunks"] == 0
    assert len(sync(changed)["added"]) >= 10


@pytest.mark.parametrize("folder,status", [("missing", 502), ("", 400)])
def test_bad_folder_id(make_client, folder, status):
    assert make_client(drive_folder_id=folder).post("/sync-drive?wait=true").status_code == status
