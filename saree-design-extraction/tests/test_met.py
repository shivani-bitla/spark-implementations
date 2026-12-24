import json

from saree_design.ingest import met


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code, self.ok = payload, status, status == 200

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400 and self.status_code != 404:
            raise RuntimeError(self.status_code)


class FakeSession:
    objects = {
        1: {"objectID": 1, "title": "Sari", "isPublicDomain": True, "primaryImage": "https://x/1.jpg",
            "tags": [{"term": "Textiles"}]},
        2: {"objectID": 2, "title": "Sari", "isPublicDomain": False, "primaryImage": "https://x/2.jpg"},
        3: {"objectID": 3, "title": "Sari fragment", "isPublicDomain": True, "primaryImage": ""},
    }

    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(url)
        if url.endswith("/search"):
            return FakeResponse({"objectIDs": [1, 2, 3, 4]})
        object_id = int(url.rsplit("/", 1)[1])
        if object_id not in self.objects:
            return FakeResponse({}, 404)
        return FakeResponse(self.objects[object_id])


def test_fetch_keeps_public_domain_with_image_and_resumes(tmp_path):
    out = tmp_path / "met.jsonl"
    assert met.fetch_objects(["sari"], out, delay=0, session=FakeSession(), progress=False) == 1
    records = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["objectID"] for r in records] == [1]
    assert records[0]["tags"] == ["Textiles"]
    second = FakeSession()
    assert met.fetch_objects(["sari"], out, delay=0, session=second, progress=False) == 0
    assert not any(call.endswith("/objects/1") for call in second.calls)
