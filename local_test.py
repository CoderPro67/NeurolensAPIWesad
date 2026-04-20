#!/usr/bin/env python3
"""
local_test.py — Quick smoke test without Docker.

Run BEFORE pushing to Render:
  python local_test.py

Requires: pip install requests numpy
The API must be running locally first:
  uvicorn app.main:app --host 0.0.0.0 --port 10000
"""

import json
import sys

import numpy as np
import requests

BASE_URL = "http://localhost:10000"
NUM_CHANNELS = 6
WINDOW_SIZE = 3840


def make_dummy_window_channel_major() -> list:
    """Returns a (6, 3840) random float list — channel-major layout."""
    return np.random.randn(NUM_CHANNELS, WINDOW_SIZE).tolist()


def make_dummy_window_time_major() -> list:
    """Returns a (3840, 6) random float list — time-major layout."""
    return np.random.randn(WINDOW_SIZE, NUM_CHANNELS).tolist()


def test_health():
    print("\n🔵 GET /health")
    resp = requests.get(f"{BASE_URL}/health", timeout=10)
    print(f"   Status: {resp.status_code}")
    print(f"   Body:   {resp.json()}")
    assert resp.status_code == 200, "Health check failed!"
    assert resp.json()["status"] == "ok"
    print("   ✅ PASSED")


def test_predict_channel_major():
    print("\n🔵 POST /predict — channel-major (6×3840)")
    payload = {"data": make_dummy_window_channel_major()}
    resp = requests.post(f"{BASE_URL}/predict", json=payload, timeout=30)
    print(f"   Status: {resp.status_code}")
    print(f"   Body:   {json.dumps(resp.json(), indent=6)}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in {"baseline", "stress", "amusement", "meditation"}
    assert 0.0 <= body["confidence"] <= 1.0
    print("   ✅ PASSED")


def test_predict_time_major():
    print("\n🔵 POST /predict — time-major (3840×6)")
    payload = {"data": make_dummy_window_time_major()}
    resp = requests.post(f"{BASE_URL}/predict", json=payload, timeout=30)
    print(f"   Status: {resp.status_code}")
    print(f"   Body:   {json.dumps(resp.json(), indent=6)}")
    assert resp.status_code == 200
    print("   ✅ PASSED")


def test_predict_invalid_shape():
    print("\n🔵 POST /predict — bad shape (should return 422)")
    payload = {"data": [[1.0, 2.0], [3.0, 4.0]]}  # nonsense shape
    resp = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)
    print(f"   Status: {resp.status_code}")
    assert resp.status_code == 422, f"Expected 422, got {resp.status_code}"
    print("   ✅ PASSED (correctly rejected)")


def test_batch_predict():
    print("\n🔵 POST /predict/batch — 3 windows")
    payload = {
        "data": [
            make_dummy_window_channel_major(),
            make_dummy_window_time_major(),
            make_dummy_window_channel_major(),
        ]
    }
    resp = requests.post(f"{BASE_URL}/predict/batch", json=payload, timeout=60)
    print(f"   Status: {resp.status_code}")
    body = resp.json()
    print(f"   Count:  {body['count']}")
    for i, r in enumerate(body["results"]):
        print(f"   [{i}] {r['prediction']} — confidence: {r['confidence']:.4f}")
    assert resp.status_code == 200
    assert body["count"] == 3
    print("   ✅ PASSED")


if __name__ == "__main__":
    print("=" * 60)
    print("  WESAD Stress API — Local Smoke Test")
    print("=" * 60)
    try:
        test_health()
        test_predict_channel_major()
        test_predict_time_major()
        test_predict_invalid_shape()
        test_batch_predict()
        print("\n✅ All tests passed!\n")
    except AssertionError as e:
        print(f"\n❌ Test FAILED: {e}")
        sys.exit(1)
    except requests.exceptions.ConnectionError:
        print(
            "\n❌ Could not connect to the API.\n"
            "   Make sure the server is running:\n"
            "   uvicorn app.main:app --host 0.0.0.0 --port 10000\n"
        )
        sys.exit(1)
