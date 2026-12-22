"""Test execution commands for the MatHud CLI.

Provides commands for running server tests (pytest) and client tests (Brython via browser).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import click

from cli.browser import BrowserAutomation
from cli.config import (
    CLIENT_TEST_POLL_INTERVAL,
    CLIENT_TEST_TIMEOUT,
    DEFAULT_PORT,
    PROJECT_ROOT,
    get_python_path,
)
from cli.screenshot import generate_default_filename
from cli.server import ServerManager


def run_server_tests(
    test_path: Optional[str] = None,
    keyword: Optional[str] = None,
    with_auth: bool = False,
    verbose: bool = True,
    extra_args: Optional[list[str]] = None,
) -> int:
    """Run server-side pytest tests.

    Args:
        test_path: Specific test file or directory to run.
        keyword: Keyword expression for test filtering (-k).
        with_auth: Enable authentication during tests.
        verbose: Enable verbose output.
        extra_args: Additional arguments to pass to pytest.

    Returns:
        pytest exit code (0 for success).
    """
    python_path = get_python_path()
    if not python_path.exists():
        click.echo(click.style(f"Python not found at {python_path}", fg="red"), err=True)
        return 1

    # Build pytest command
    cmd = [str(python_path), "-m", "pytest"]

    # Test path
    if test_path:
        cmd.append(test_path)
    else:
        cmd.append("server_tests")

    # Verbose flag
    if verbose:
        cmd.append("-v")

    # Keyword filter
    if keyword:
        cmd.extend(["-k", keyword])

    # Extra args
    if extra_args:
        cmd.extend(extra_args)

    # Set up environment
    env = os.environ.copy()
    if not with_auth:
        env["REQUIRE_AUTH"] = "false"

    # Add client path to PYTHONPATH for pure-Python tests
    client_root = PROJECT_ROOT / "static" / "client"
    if client_root.exists():
        existing = env.get("PYTHONPATH", "")
        sep = ";" if sys.platform == "win32" else ":"
        if existing:
            env["PYTHONPATH"] = f"{client_root}{sep}{existing}"
        else:
            env["PYTHONPATH"] = str(client_root)

    click.echo(f"Running: {' '.join(cmd)}")
    if not with_auth:
        click.echo("Test mode: authentication disabled")

    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    return result.returncode


def run_lint(
    ruff_only: bool = False,
    mypy_only: bool = False,
    fix: bool = False,
    verbose: bool = True,
) -> int:
    """Run linting tools (ruff and mypy).

    Args:
        ruff_only: Only run ruff, skip mypy.
        mypy_only: Only run mypy, skip ruff.
        fix: Apply ruff auto-fixes.
        verbose: Enable verbose output.

    Returns:
        Combined exit code (0 if all passed).
    """
    python_path = get_python_path()
    if not python_path.exists():
        click.echo(click.style(f"Python not found at {python_path}", fg="red"), err=True)
        return 1

    combined_exit = 0

    # Run ruff
    if not mypy_only:
        ruff_cmd = [str(python_path), "-m", "ruff", "check"]
        if fix:
            ruff_cmd.append("--fix")
        ruff_cmd.append(".")

        click.echo(f"Running: {' '.join(ruff_cmd)}")
        result = subprocess.run(ruff_cmd, cwd=str(PROJECT_ROOT))
        if result.returncode != 0:
            click.echo(click.style("Ruff check failed.", fg="red"))
            combined_exit = result.returncode
        else:
            click.echo(click.style("Ruff check passed.", fg="green"))

    # Run mypy
    if not ruff_only:
        mypy_cmd = [str(python_path), "-m", "mypy"]
        if not verbose:
            mypy_cmd.append("--no-error-summary")

        click.echo(f"Running: {' '.join(mypy_cmd)}")
        result = subprocess.run(mypy_cmd, cwd=str(PROJECT_ROOT))
        if result.returncode != 0:
            click.echo(click.style("Mypy check failed.", fg="red"))
            if combined_exit == 0:
                combined_exit = result.returncode
        else:
            click.echo(click.style("Mypy check passed.", fg="green"))

    return combined_exit


def run_client_tests(
    port: int = DEFAULT_PORT,
    timeout: int = CLIENT_TEST_TIMEOUT,
    headless: bool = True,
    start_server: bool = False,
    capture_screenshot: bool = True,
    screenshot_path: Optional[str] = None,
) -> dict:
    """Run client-side Brython tests via headless browser.

    Args:
        port: Server port number.
        timeout: Maximum time to wait for tests.
        headless: Run browser in headless mode.
        start_server: Start server if not running.
        capture_screenshot: Capture screenshot after tests complete.
        screenshot_path: Custom path for screenshot output.

    Returns:
        Test results dictionary with optional 'screenshot' key.
    """
    manager = ServerManager(port=port)
    server_was_started = False

    # Check if server is running
    if not manager.is_server_running():
        if start_server:
            click.echo("Starting server...")
            success, message = manager.start(
                wait=True,
                auto_increment_port=True,
                max_port_tries=25,
            )
            if not success:
                return {"status": "error", "error": f"Failed to start server: {message}"}
            server_was_started = True
            # If the requested port was occupied, startup may have advanced to the next
            # available port. Keep browser and shutdown paths aligned with the manager.
            port = manager.port
        else:
            return {
                "status": "error",
                "error": f"Server is not running on port {port}. Start it with 'mathud server start' or use --start-server.",
            }

    try:
        with BrowserAutomation(port=port, headless=headless) as browser:
            click.echo(f"Navigating to http://127.0.0.1:{port}/...")

            if not browser.navigate_to_app():
                return {"status": "error", "error": "Failed to navigate to application"}

            click.echo("Waiting for application to be ready...")
            if not browser.wait_for_app_ready():
                return {"status": "error", "error": "Application did not become ready in time"}

            click.echo("Starting tests...")
            start_result = browser.start_tests()
            if start_result.get("status") == "error":
                return start_result

            click.echo(f"Waiting for tests to complete (timeout: {timeout}s)...")
            results = browser.poll_test_results(timeout=timeout, poll_interval=CLIENT_TEST_POLL_INTERVAL)

            # Capture screenshot before browser closes
            if capture_screenshot and results.get("status") not in ("error", "timeout"):
                time.sleep(1)  # Allow UI to update with final results
                output_path = Path(screenshot_path) if screenshot_path else generate_default_filename("test_results")
                output_path.parent.mkdir(parents=True, exist_ok=True)
                if browser.capture_screenshot(str(output_path)):
                    results["screenshot"] = str(output_path)

            return results

    finally:
        # Stop server if we started it
        if server_was_started:
            click.echo("Stopping server...")
            stopped, message = manager.stop()
            if not stopped:
                click.echo(click.style(f"Warning: {message}", fg="yellow"), err=True)


def client_run_problem(results: dict) -> Optional[str]:
    """Why a client run gave no usable results (error, timeout, page reloaded, nothing ran), or None."""
    status = results.get("status")
    if status == "error":
        return f"Error: {results.get('error', 'Unknown error')}"
    if status == "timeout":
        return f"Timeout: {results.get('error', 'Tests timed out')}"
    if not results.get("tests_run"):
        return f"Error: no tests ran (status: {status or 'finished'})"
    return None


def client_run_passed(results: dict) -> bool:
    """True when tests ran and none failed."""
    return client_run_problem(results) is None and not results.get("failures") and not results.get("errors")


@click.group()
def test() -> None:
    """Run MatHud tests."""
    pass


@test.command("server")
@click.argument("test_path", required=False)
@click.option("-k", "--keyword", help="Only run tests matching keyword expression")
@click.option("--with-auth", is_flag=True, help="Enable authentication during tests")
@click.option("-q", "--quiet", is_flag=True, help="Decrease verbosity")
@click.option("--extra", "-e", multiple=True, help="Extra arguments to pass to pytest")
def server_cmd(
    test_path: Optional[str],
    keyword: Optional[str],
    with_auth: bool,
    quiet: bool,
    extra: tuple[str, ...],
) -> None:
    """Run server-side pytest tests.

    Optionally specify a TEST_PATH to run specific tests.
    """
    exit_code = run_server_tests(
        test_path=test_path,
        keyword=keyword,
        with_auth=with_auth,
        verbose=not quiet,
        extra_args=list(extra) if extra else None,
    )
    raise SystemExit(exit_code)


def _resolve_git_hooks_dir() -> Optional[Path]:
    """Resolve the git hooks directory for the repository at PROJECT_ROOT.

    Uses ``git rev-parse --git-path hooks`` so linked worktrees resolve to the
    shared hooks directory and ``core.hooksPath`` is respected. Also checks
    that git's worktree root is PROJECT_ROOT, so a copy of the project nested
    inside some other repository does not install into that repository.

    Returns:
        Absolute path to the hooks directory, or None if git could not resolve it.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel", "--git-path", "hooks"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
        )
    except OSError as e:
        click.echo(click.style(f"Could not run git to locate the hooks directory: {e}", fg="red"), err=True)
        return None

    if result.returncode != 0:
        detail = os.fsdecode(result.stderr).strip() or f"exit code {result.returncode}"
        click.echo(click.style(f"Could not locate the git hooks directory: {detail}", fg="red"), err=True)
        return None

    # Decode as filesystem paths: Git for Windows emits UTF-8 regardless of the locale codepage.
    stdout = os.fsdecode(result.stdout)
    lines = stdout.splitlines()
    if len(lines) != 2:
        click.echo(click.style(f"Unexpected output from git rev-parse: {stdout!r}", fg="red"), err=True)
        return None

    toplevel, hooks_path = lines
    if Path(toplevel).resolve() != PROJECT_ROOT.resolve():
        click.echo(
            click.style(f"{PROJECT_ROOT} is not the root of a git checkout (git found {toplevel})", fg="red"),
            err=True,
        )
        return None

    hooks_dir = Path(hooks_path)
    if not hooks_dir.is_absolute():
        hooks_dir = PROJECT_ROOT / hooks_dir
    return hooks_dir


def install_pre_commit_hook() -> bool:
    """Install the pre-commit hook from hooks/pre-commit into the git hooks directory.

    Works from the main checkout and from linked worktrees (which share the
    main repository's hooks directory).

    Returns:
        True if installed successfully, False otherwise.
    """
    source = PROJECT_ROOT / "hooks" / "pre-commit"

    if not source.exists():
        click.echo(click.style("Hook source not found: hooks/pre-commit", fg="red"), err=True)
        return False

    hooks_dir = _resolve_git_hooks_dir()
    if hooks_dir is None:
        return False

    target = hooks_dir / "pre-commit"
    try:
        hooks_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    except OSError as e:
        click.echo(click.style(f"Failed to install pre-commit hook to {target}: {e}", fg="red"), err=True)
        return False

    # Make executable on Unix
    if sys.platform != "win32":
        target.chmod(target.stat().st_mode | 0o111)

    click.echo(click.style(f"Pre-commit hook installed to {target}", fg="green"))
    return True


@test.command("lint")
@click.option("--ruff-only", is_flag=True, help="Only run ruff, skip mypy")
@click.option("--mypy-only", is_flag=True, help="Only run mypy, skip ruff")
@click.option("--fix", is_flag=True, help="Apply ruff auto-fixes")
@click.option("-q", "--quiet", is_flag=True, help="Decrease verbosity")
@click.option("--install-hook", is_flag=True, help="Install pre-commit git hook")
def lint_cmd(ruff_only: bool, mypy_only: bool, fix: bool, quiet: bool, install_hook: bool) -> None:
    """Run linting (ruff + mypy)."""
    if install_hook:
        success = install_pre_commit_hook()
        raise SystemExit(0 if success else 1)

    if ruff_only and mypy_only:
        click.echo(click.style("Cannot specify both --ruff-only and --mypy-only", fg="red"), err=True)
        raise SystemExit(1)

    exit_code = run_lint(
        ruff_only=ruff_only,
        mypy_only=mypy_only,
        fix=fix,
        verbose=not quiet,
    )
    raise SystemExit(exit_code)


@test.command("client")
@click.option(
    "--port",
    "-p",
    default=DEFAULT_PORT,
    type=int,
    help=f"Server port (default: {DEFAULT_PORT})",
)
@click.option(
    "--timeout",
    "-t",
    default=CLIENT_TEST_TIMEOUT,
    type=int,
    help=f"Test timeout in seconds (default: {CLIENT_TEST_TIMEOUT})",
)
@click.option("--no-headless", is_flag=True, help="Show browser window")
@click.option("--start-server", is_flag=True, help="Start server if not running")
@click.option("--json", "as_json", is_flag=True, help="Output results as JSON")
@click.option(
    "--screenshot-output",
    "-o",
    type=click.Path(),
    help="Screenshot output path (default: cli/output/test_results_<timestamp>.png)",
)
@click.option("--no-screenshot", is_flag=True, help="Disable automatic screenshot")
def client_cmd(
    port: int,
    timeout: int,
    no_headless: bool,
    start_server: bool,
    as_json: bool,
    screenshot_output: Optional[str],
    no_screenshot: bool,
) -> None:
    """Run client-side Brython tests via headless Chrome."""
    results = run_client_tests(
        port=port,
        timeout=timeout,
        headless=not no_headless,
        start_server=start_server,
        capture_screenshot=not no_screenshot,
        screenshot_path=screenshot_output,
    )

    if as_json:
        click.echo(json.dumps(results, indent=2))
        if not client_run_passed(results):
            raise SystemExit(1)
    else:
        problem = client_run_problem(results)
        if problem is not None:
            click.echo(click.style(problem, fg="red"), err=True)
            raise SystemExit(1)
        else:
            # Display test results
            tests_run = results.get("tests_run", 0)
            failures = results.get("failures", 0)
            errors = results.get("errors", 0)

            click.echo()
            click.echo(click.style("=== Test Results ===", bold=True))
            click.echo(f"Tests run: {tests_run}")

            if failures == 0 and errors == 0:
                click.echo(click.style(f"Failures: {failures}", fg="green"))
                click.echo(click.style(f"Errors: {errors}", fg="green"))
                click.echo(click.style("\nAll tests passed!", fg="green", bold=True))
                if results.get("screenshot"):
                    click.echo(f"\nScreenshot saved to: {results['screenshot']}")
            else:
                click.echo(click.style(f"Failures: {failures}", fg="red" if failures else "green"))
                click.echo(click.style(f"Errors: {errors}", fg="red" if errors else "green"))

                if results.get("failing_tests"):
                    click.echo(click.style("\nFailing tests:", fg="red"))
                    for fail in results["failing_tests"]:
                        click.echo(f"  - {fail.get('test', 'Unknown')}: {fail.get('error', '')}")

                if results.get("error_tests"):
                    click.echo(click.style("\nError tests:", fg="red"))
                    for err in results["error_tests"]:
                        click.echo(f"  - {err.get('test', 'Unknown')}: {err.get('error', '')}")

                if results.get("screenshot"):
                    click.echo(f"\nScreenshot saved to: {results['screenshot']}")
                raise SystemExit(1)


@test.command("all")
@click.option(
    "--port",
    "-p",
    default=DEFAULT_PORT,
    type=int,
    help=f"Server port (default: {DEFAULT_PORT})",
)
@click.option("--with-auth", is_flag=True, help="Enable authentication for server tests")
@click.option("--start-server", is_flag=True, help="Start server for client tests if not running")
@click.option("--skip-lint", is_flag=True, help="Skip lint checks")
def all_cmd(port: int, with_auth: bool, start_server: bool, skip_lint: bool) -> None:
    """Run lint, server, and client test suites."""
    if not skip_lint:
        click.echo(click.style("=== Running Lint ===", bold=True))
        lint_exit = run_lint()
        if lint_exit != 0:
            click.echo(click.style("\nLint failed. Skipping remaining tests.", fg="red"))
            raise SystemExit(lint_exit)
        click.echo()

    click.echo(click.style("=== Running Server Tests ===", bold=True))
    server_exit = run_server_tests(with_auth=with_auth)

    if server_exit != 0:
        click.echo(click.style("\nServer tests failed. Skipping client tests.", fg="red"))
        raise SystemExit(server_exit)

    click.echo()
    click.echo(click.style("=== Running Client Tests ===", bold=True))
    results = run_client_tests(port=port, start_server=start_server)

    problem = client_run_problem(results)
    if problem is not None:
        click.echo(click.style(problem, fg="red"), err=True)
        raise SystemExit(1)

    failures = results.get("failures", 0)
    errors = results.get("errors", 0)

    if failures > 0 or errors > 0:
        click.echo(click.style(f"\nClient tests: {failures} failures, {errors} errors", fg="red"))
        if results.get("screenshot"):
            click.echo(f"Screenshot saved to: {results['screenshot']}")
        raise SystemExit(1)

    lint_label = "Lint + " if not skip_lint else ""
    click.echo(
        click.style(
            f"\nAll passed! ({lint_label}Server + {results.get('tests_run', 0)} client tests)", fg="green", bold=True
        )
    )
    if results.get("screenshot"):
        click.echo(f"\nScreenshot saved to: {results['screenshot']}")


# Scenario tests live in their own package (cli/scenarios/); registered here so they run as `test scenarios`.
from cli.scenarios.command import scenarios_cmd  # noqa: E402

test.add_command(scenarios_cmd)

# The performance benchmark (cli/perf.py), registered here so it runs as `test perf`.
from cli.perf import perf_cmd  # noqa: E402

test.add_command(perf_cmd)
