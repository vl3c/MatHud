"""Other web sites must not reach a local app, and every answer carries the security headers."""

from __future__ import annotations

import mimetypes
import os
import unittest
from typing import Dict, Optional
from unittest.mock import patch

from werkzeug.test import TestResponse

from server.app_manager import AppManager
from server.request_protection import ALLOWED_HOSTS_ENV


class _AppTestCase(unittest.TestCase):
    ENV: Dict[str, str] = {"REQUIRE_AUTH": "false", ALLOWED_HOSTS_ENV: ""}

    def setUp(self) -> None:
        env = patch.dict(os.environ, self.ENV)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("PORT", None)
        self.client = AppManager.create_app().test_client()

    def _list(self, host: str) -> TestResponse:
        return self.client.get("/list_workspaces", headers={"Host": host})

    def _new_conversation(self, headers: Dict[str, str], host: Optional[str] = None) -> int:
        response = self.client.post("/new_conversation", headers={"Host": host or "127.0.0.1:5000", **headers})
        return int(response.status_code)


class TestLocalApp(_AppTestCase):
    def test_answers_to_the_names_of_this_computer(self) -> None:
        for host in ("127.0.0.1", "127.0.0.1:5004", "localhost:5000", "LOCALHOST:5000", "[::1]:5000"):
            with self.subTest(host=host):
                self.assertEqual(self._list(host).status_code, 200)

    def test_refuses_a_domain_pointed_at_this_computer(self) -> None:
        for host in ("evil.example:5000", "localhost.evil.example", "127.0.0.1.evil.example:5000", "a@localhost", "["):
            with self.subTest(host=host):
                response = self._list(host)
                self.assertEqual(response.status_code, 403)
                self.assertIn(ALLOWED_HOSTS_ENV, response.get_json()["message"])

    def test_refuses_the_page_and_static_files_too(self) -> None:
        for path in ("/", "/static/mathjs_guard.js", "/no/such/page"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path, headers={"Host": "evil.example"}).status_code, 403)

    def test_further_names_can_be_allowed(self) -> None:
        with patch.dict(os.environ, {ALLOWED_HOSTS_ENV: "MatHud.test, other.test:5000"}):
            self.assertEqual(self._list("mathud.test:5000").status_code, 200)
            self.assertEqual(self._list("other.test").status_code, 200)
            self.assertEqual(self._list("evil.example").status_code, 403)

    def test_refuses_what_another_site_sends(self) -> None:
        for headers in (
            {"Sec-Fetch-Site": "cross-site"},
            {"Sec-Fetch-Site": "same-site"},  # another port of this computer
            {"Origin": "https://evil.example"},
            {"Origin": "http://127.0.0.1:3000"},
            {"Origin": "null"},
        ):
            with self.subTest(headers=headers):
                self.assertEqual(self._new_conversation(headers), 403)

    def test_accepts_its_own_page_and_programs(self) -> None:
        for headers in ({}, {"Sec-Fetch-Site": "same-origin"}, {"Origin": "http://127.0.0.1:5000"}):
            with self.subTest(headers=headers):
                self.assertEqual(self._new_conversation(headers), 200)

    def test_a_link_from_another_site_opens_the_app(self) -> None:
        response = self.client.get("/", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(response.status_code, 200)

    def test_every_answer_has_the_security_headers(self) -> None:
        for path in ("/", "/static/mathjs_guard.js", "/no/such/page"):
            with self.subTest(path=path):
                headers = self.client.get(path).headers
                self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
                self.assertEqual(headers["X-Frame-Options"], "DENY")
                self.assertEqual(headers["Referrer-Policy"], "same-origin")

    def test_scripts_have_a_script_type_whatever_the_system_says(self) -> None:
        """Windows can have text/plain registered for .js; with nosniff the page would stay empty."""
        mimetypes.add_type("text/plain", ".js")
        client = AppManager.create_app().test_client()
        self.assertTrue(client.get("/static/mathjs_guard.js").headers["Content-Type"].startswith("text/javascript"))


class TestAppWithLogin(_AppTestCase):
    ENV = {"REQUIRE_AUTH": "true", "AUTH_PIN": "a long passphrase", ALLOWED_HOSTS_ENV: ""}

    def test_answers_to_any_name_but_not_to_other_sites(self) -> None:
        self.assertEqual(self.client.get("/login", headers={"Host": "mathud.example"}).status_code, 200)
        self.assertEqual(self._new_conversation({"Sec-Fetch-Site": "cross-site"}, "mathud.example"), 403)


class TestAccessCodeWarning(unittest.TestCase):
    def _warns(self, env: Dict[str, str]) -> bool:
        with patch.dict(os.environ, {"MATHUD_LOCAL_MODE": "", **env}), patch("server.app_manager._logger") as logger:
            AppManager._warn_about_a_short_access_code()
        return bool(logger.warning.called)

    def test_warns_about_a_short_code_only_when_deployed(self) -> None:
        self.assertTrue(self._warns({"PORT": "8000", "AUTH_PIN": "123456"}))
        self.assertFalse(self._warns({"PORT": "8000", "AUTH_PIN": "correct horse battery"}))
        self.assertFalse(self._warns({"PORT": "8000", "MATHUD_LOCAL_MODE": "1", "AUTH_PIN": "123456"}))


if __name__ == "__main__":
    unittest.main()
