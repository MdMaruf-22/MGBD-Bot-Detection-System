import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from detector.services import twitter_client as client


def response(payload, status=200):
    return Mock(status_code=status, text="", ok=status < 400, json=Mock(return_value=payload))


@patch.object(client.time, "sleep")
@patch.object(client.requests, "get")
class TimelineTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(
            TWITTER_PROVIDER="blipbird", BLIPBIRD_API_KEY="new",
            TWITTERAPI_IO_KEY="old", TWITTERAPI_IO_BASE_URL="https://legacy.invalid",
        )
        config = patch.object(client, "settings", self.config)
        config.start()
        self.addCleanup(config.stop)

    def test_prediction_inputs(self, get, sleep):
        user = {"id": "42", "createdAt": "2020-01-02T03:04:05.000000Z"}
        first = {"id": "3", "text": "new"}
        get.side_effect = [
            response({"status": "success", "data": user}),
            response({"tweets": [first], "has_next_page": True, "next_cursor": "c"}),
            response({"tweets": [first, {"id": "2"}, {"id": "1"}]}),
        ]
        profile = client.get_user_info("sample")
        tweets = client.get_tweet_timeline(profile["id"], max_tweets=2)
        self.assertEqual([t["id"] for t in tweets], ["3", "2"])
        for call in get.call_args_list:
            self.assertTrue(call.args[0].startswith("https://api.blipbird.com/twitter/user/"))
            self.assertEqual(call.kwargs["headers"], {"x-api-key": "new"})
            self.assertFalse(call.kwargs["allow_redirects"])
        self.assertEqual(get.call_args.kwargs["params"], {"userId": "42", "cursor": "c"})

    def test_legacy_key_and_nested_tweets(self, get, sleep):
        self.config.TWITTER_PROVIDER = "twitterapi"
        get.return_value = response({"data": {"tweets": [{"id": "9"}]}})
        self.assertEqual(client.get_tweet_timeline("42"), [{"id": "9"}])
        self.assertEqual(get.call_args.args[0], "https://legacy.invalid/twitter/user/tweet_timeline")
        self.assertEqual(get.call_args.kwargs["headers"], {"x-api-key": "old"})

    def test_missing_key_does_not_reuse_legacy_key(self, get, sleep):
        self.config.BLIPBIRD_API_KEY = ""
        get.return_value = response({"data": {"id": "42"}})
        with self.assertRaises(client.UpstreamAPIError):
            client.get_user_info("sample")
        get.assert_not_called()

    def test_repeated_cursor_stops(self, get, sleep):
        get.return_value = response({"tweets": [{"id": "3"}], "has_next_page": True, "next_cursor": "c"})
        self.assertEqual(client.get_tweet_timeline("42"), [{"id": "3"}])
        self.assertEqual(get.call_count, 2)

    def test_lookup_error_is_not_an_empty_timeline(self, get, sleep):
        get.return_value = response({"status": "error", "message": "user not found", "tweets": []})
        with self.assertRaises(client.UserNotFoundError):
            client.get_tweet_timeline("42")
        get.return_value = response({"status": "success", "tweets": []})
        self.assertEqual(client.get_tweet_timeline("42"), [])

    def test_page_limit_and_http_errors(self, get, sleep):
        get.side_effect = [
            response({"tweets": [{"id": str(i)}], "has_next_page": True, "next_cursor": str(i)})
            for i in range(8)
        ]
        self.assertEqual(len(client.get_tweet_timeline("42")), 8)
        self.assertEqual(get.call_count, 8)
        get.side_effect = [response({}, 410)]
        with self.assertRaises(client.UpstreamAPIError):
            client.get_tweet_timeline("42")
        self.assertEqual(get.call_count, 9)
