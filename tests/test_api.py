"""Tests for FastAPI endpoints, job lifecycle, security guards, and storage cleanup."""
import json
import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import app as app_module


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for d in ["storage/uploads", "storage/stems", "storage/outputs", "storage/jobs", "models/presets"]:
        os.makedirs(d, exist_ok=True)
    with app_module.jobs_lock:
        app_module.jobs_db.clear()
        app_module.rate_limit_hits.clear()
    yield


def test_health_and_models_catalog():
    client = TestClient(app_module.app)
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "healthy"
    assert "free_vram_gb" in body
    assert "queue_length" in body
    assert "active_jobs" in body

    models = client.get("/api/models")
    assert models.status_code == 200
    data = models.json()
    assert [e["id"] for e in data["engines"]] == ["seed-vc", "yingmusic", "hybrid-svc"]
    assert data["models"][0]["id"] == "zero-shot"


def test_create_job_validation_and_debug_gate():
    client = TestClient(app_module.app)
    res = client.post(
        "/api/jobs",
        json={
            "engine": "yingmusic",
            "model_id": "zero-shot",
            "options": {"diffusion_steps": 10, "output_format": "wav", "reference_type": "speaking"},
        },
    )
    assert res.status_code == 200
    jid = res.json()["job_id"]
    assert res.json()["engine"] == "yingmusic"

    status = client.get(f"/api/jobs/{jid}").json()
    assert status["output_format"] == "wav"
    assert status["reference_type"] == "speaking"

    # Debug endpoint is disabled by default
    assert client.get(f"/api/jobs/{jid}/debug").status_code == 404

    # Unknown model_id returns 400
    bad = client.post("/api/jobs", json={"engine": "seed-vc", "model_id": "nonexistent_preset"})
    assert bad.status_code == 400


def test_upload_start_download_and_delete_cleans_stems():
    client = TestClient(app_module.app)
    jid = client.post("/api/jobs", json={"engine": "seed-vc", "options": {"output_format": "wav"}}).json()["job_id"]

    # Invalid file_type
    bad_ft = client.post(f"/api/jobs/{jid}/upload/other", files={"file": ("a.wav", b"0" * 200, "audio/wav")})
    assert bad_ft.status_code == 400

    with patch("app.inspect_audio_container", return_value={"duration_sec": 12.0}), \
         patch("app.transcode_to_clean_wav", side_effect=lambda src, dst: open(dst, "wb").write(b"RIFF" + b"0" * 200)):
        r1 = client.post(f"/api/jobs/{jid}/upload/song", files={"file": ("song.mp3", b"1" * 512, "audio/mpeg")})
        assert r1.status_code == 200
        assert r1.json()["status"] == "CREATED"

        r2 = client.post(f"/api/jobs/{jid}/upload/sample", files={"file": ("ref.wav", b"2" * 512, "audio/wav")})
        assert r2.status_code == 200
        assert r2.json()["status"] == "UPLOADED"

    # Reject start without consent
    no_consent = client.post(f"/api/jobs/{jid}/start", data={"consent": "false"})
    assert no_consent.status_code == 400

    # Queue job once
    with patch.object(app_module.job_queue, "put") as mock_put:
        s1 = client.post(f"/api/jobs/{jid}/start", data={"consent": "true"})
        assert s1.status_code == 200
        assert s1.json()["status"] == "QUEUED"
        assert mock_put.call_count == 1

        # Second start from QUEUED must fail with 409 Conflict
        s2 = client.post(f"/api/jobs/{jid}/start", data={"consent": "true"})
        assert s2.status_code == 409

    # Simulate stems & outputs on disk, verify WAV download & full cleanup on DELETE
    stems_dir = f"storage/stems/{jid}"
    os.makedirs(stems_dir, exist_ok=True)
    with open(f"{stems_dir}/lead.wav", "wb") as f:
        f.write(b"lead")
    out_wav = f"storage/outputs/{jid}_final_mix.wav"
    with open(out_wav, "wb") as f:
        f.write(b"WAVDATA")
    with app_module.jobs_lock:
        app_module.jobs_db[jid]["disk_outputs"] = {"final_mix_wav": out_wav}

    dl = client.get(f"/api/jobs/{jid}/download/final_mix")
    assert dl.status_code == 200
    assert dl.headers["content-type"].startswith("audio/wav")
    assert dl.content == b"WAVDATA"

    deleted = client.delete(f"/api/jobs/{jid}")
    assert deleted.status_code == 200
    assert not os.path.exists(stems_dir)
    assert not os.path.exists(out_wav)
    assert not os.path.exists(f"storage/jobs/{jid}.json")


def test_load_persisted_jobs_marks_in_progress_failed():
    jid = "persisted-job-1"
    with open(f"storage/jobs/{jid}.json", "w", encoding="utf-8") as f:
        json.dump({"job_id": jid, "status": "CONVERTING", "progress": 50, "message": "working"}, f)

    app_module.load_persisted_jobs()
    with app_module.jobs_lock:
        assert app_module.jobs_db[jid]["status"] == "FAILED"
        assert "restarted" in app_module.jobs_db[jid]["error"].lower()
    with open(f"storage/jobs/{jid}.json", "r", encoding="utf-8") as f:
        persisted = json.load(f)
    assert persisted["status"] == "FAILED"


def test_upload_error_handling_status_lock_and_rate_limit_order():
    client = TestClient(app_module.app)
    jid = client.post("/api/jobs", json={"engine": "seed-vc"}).json()["job_id"]

    # Missing ffmpeg returns 503 instead of unhandled 500
    with patch("app.inspect_audio_container", return_value={"duration_sec": 5.0}), \
         patch("app.transcode_to_clean_wav", side_effect=FileNotFoundError("ffmpeg not found")):
        r_missing_ffmpeg = client.post(
            f"/api/jobs/{jid}/upload/song",
            files={"file": ("song.mp3", b"1" * 512, "audio/mpeg")},
        )
        assert r_missing_ffmpeg.status_code == 503

    # Invalid/unplayable audio during ffmpeg transcode returns 400
    with patch("app.inspect_audio_container", return_value={"duration_sec": 5.0}), \
         patch("app.transcode_to_clean_wav", side_effect=RuntimeError("bad stream")):
        r_bad_audio = client.post(
            f"/api/jobs/{jid}/upload/song",
            files={"file": ("song.mp3", b"1" * 512, "audio/mpeg")},
        )
        assert r_bad_audio.status_code == 400

    # Failed 404/400 start attempts must NOT consume rate limit quota
    for _ in range(app_module.RATE_LIMIT_PER_HOUR + 2):
        assert client.post("/api/jobs/does-not-exist/start", data={"consent": "true"}).status_code == 404
        assert client.post(f"/api/jobs/{jid}/start", data={"consent": "true"}).status_code == 400

    with patch("app.inspect_audio_container", return_value={"duration_sec": 5.0}), \
         patch("app.transcode_to_clean_wav", side_effect=lambda src, dst: open(dst, "wb").write(b"RIFF" + b"0" * 200)):
        assert client.post(f"/api/jobs/{jid}/upload/song", files={"file": ("song.mp3", b"1" * 512, "audio/mpeg")}).status_code == 200
        assert client.post(f"/api/jobs/{jid}/upload/sample", files={"file": ("ref.wav", b"2" * 512, "audio/wav")}).status_code == 200

    with patch.object(app_module.job_queue, "put"):
        assert client.post(f"/api/jobs/{jid}/start", data={"consent": "true"}).status_code == 200

    # Uploading while job is QUEUED must be rejected with 409 Conflict
    r_locked = client.post(f"/api/jobs/{jid}/upload/song", files={"file": ("song.mp3", b"1" * 512, "audio/mpeg")})
    assert r_locked.status_code == 409


def test_create_job_engine_precedence():
    client = TestClient(app_module.app)
    r1 = client.post("/api/jobs", json={"engine": "seed-vc", "options": {"engine": "yingmusic"}})
    assert r1.status_code == 200
    assert r1.json()["engine"] == "seed-vc"

    r2 = client.post("/api/jobs", json={"options": {"engine": "hybrid-svc"}})
    assert r2.status_code == 200
    assert r2.json()["engine"] == "hybrid-svc"
