from main import handle


def test_health():
    code, body = handle("/health")
    assert code == 200
    assert body["status"] == "ok"


def test_hello():
    assert handle("/hello")[0] == 200


def test_not_found():
    assert handle("/nope")[0] == 404
