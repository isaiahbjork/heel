from go2hub import discover
from go2hub.discover import find_dog


def fake(open_ips, host=None, mc=(), last=None):
    return dict(probe=lambda ip: ip in open_ips, resolve=lambda n: host, multicast=lambda: list(mc), last=lambda: last)


def test_override_wins():
    assert find_dog("10.0.0.9", **fake(set(), host="1.1.1.1")) == ("10.0.0.9", "override")


def test_order_hostname_multicast_last():
    assert find_dog(None, **fake({"1.1.1.1", "2.2.2.2"}, host="1.1.1.1", mc=["2.2.2.2"])) == ("1.1.1.1", "hostname")
    assert find_dog(None, **fake({"2.2.2.2"}, host="1.1.1.1", mc=["2.2.2.2"], last="3.3.3.3")) == ("2.2.2.2", "multicast")
    assert find_dog(None, **fake({"3.3.3.3"}, host=None, mc=[], last="3.3.3.3")) == ("3.3.3.3", "last")
    assert find_dog(None, **fake(set(), host="1.1.1.1", mc=["2.2.2.2"], last="3.3.3.3")) == (None, "none")


def test_last_file(tmp_path):
    p = tmp_path / "dog"
    assert discover.load_last(p) is None
    discover.save_last("192.0.2.10", p)
    assert discover.load_last(p) == "192.0.2.10"


def test_ap_mode_address_after_multicast_before_last():
    """Field mode: Mac + phone on the dog's own Wi-Fi (AP), no unitree.lan, no multicast answer."""
    assert find_dog(None, **fake({"192.168.12.1"}, host=None, mc=[], last="3.3.3.3")) == ("192.168.12.1", "ap")
    assert find_dog(None, **fake({"192.168.12.1", "2.2.2.2"}, mc=["2.2.2.2"])) == ("2.2.2.2", "multicast")


def test_no_cloud_at_runtime():
    """The AES key comes only from ~/.unitree_go2_aes.txt; the link uses LocalSTA with no account, so the driver
    never calls fetch_token / fetch_public_key / fetch_turn_server_info (those are Remote-only)."""
    import inspect
    from go2hub import config, link
    src = inspect.getsource(link)
    assert "WebRTCConnectionMethod.LocalSTA" in src and "Remote" not in src
    assert "username" not in src and "password" not in src and "fetch_" not in src
    assert config.KEY_PATH.name == ".unitree_go2_aes.txt"
