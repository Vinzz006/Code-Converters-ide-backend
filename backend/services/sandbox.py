import asyncio
import os
import re
import time
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv()

# Track all active sandboxes across sessions to prevent leaks
_active_sandboxes: list = []


class SandboxExecutionService:
    def __init__(self):
        self.api_key = os.getenv("E2B_API_KEY")

    @classmethod
    async def teardown_all(cls):
        """Disposes and kills all active running E2B sandboxes to prevent resource leaks."""
        global _active_sandboxes
        killed_count = 0
        for sb in list(_active_sandboxes):
            try:
                if hasattr(sb, "kill"):
                    await sb.kill()
                    killed_count += 1
                elif hasattr(sb, "close"):
                    await sb.close()
                    killed_count += 1
            except Exception as e:
                print(f"[Sandbox Teardown] Error killing sandbox: {e}")
        _active_sandboxes.clear()
        print(f"[Sandbox Teardown] Terminated {killed_count} active sandboxes.")
        return killed_count

    async def start_preview_server(
        self,
        code: str,
        start_cmd: str = "python -m http.server 3000",
        port: int = 3000,
        language: str = "javascript",
    ) -> Dict[str, Any]:
        """
        Writes the translated code into the E2B Sandbox, executes the START_CMD in the background,
        and retrieves the assigned public sandbox URL for port 3000.
        """
        api_key = self.api_key or os.getenv("E2B_API_KEY")
        
        try:
            from e2b_code_interpreter import AsyncSandbox  # type: ignore
        except ImportError:
            return {
                "success": False,
                "preview_url": None,
                "host": None,
                "error": "e2b-code-interpreter not installed",
            }

        try:
            sandbox_kwargs = {}
            if api_key:
                sandbox_kwargs["api_key"] = api_key

            sandbox = await AsyncSandbox.create(**sandbox_kwargs)
            _active_sandboxes.append(sandbox)
            
            # Write entry point file according to target language
            lang_lower = language.lower().strip()
            if "html" in lang_lower or "<!doctype" in code.lower() or "<html" in code.lower():
                await sandbox.files.write("index.html", code)
            elif lang_lower in ["javascript", "js", "node", "typescript", "ts"]:
                await sandbox.files.write("index.js", code)
                await sandbox.files.write("index.html", f"<!DOCTYPE html><html><head><title>App</title></head><body><div id='app'></div><script>{code}</script></body></html>")
            elif lang_lower in ["python", "py"]:
                await sandbox.files.write("app.py", code)
                await sandbox.files.write("index.html", f"<!DOCTYPE html><html><body><h1>Python App</h1><pre>{code}</pre></body></html>")
            else:
                await sandbox.files.write("index.html", code)

            # Start server in background using E2B commands
            if hasattr(sandbox, "commands") and hasattr(sandbox.commands, "run"):
                process = await sandbox.commands.run(start_cmd, background=True)
            
            # Fetch assigned public URL for port 3000
            preview_url = None
            host = None
            if hasattr(sandbox, "get_host"):
                host = sandbox.get_host(port)
                preview_url = f"https://{host}"
            elif hasattr(sandbox, "get_url"):
                preview_url = sandbox.get_url(port)

            return {
                "success": True,
                "preview_url": preview_url,
                "host": host,
                "start_cmd": start_cmd,
                "error": None,
            }
        except Exception as e:
            return {
                "success": False,
                "preview_url": None,
                "host": None,
                "start_cmd": start_cmd,
                "error": str(e),
            }

    SUPPORTED_KERNEL_LANGUAGES = {
        "python": "python",
        "py": "python",
        "javascript": "javascript",
        "js": "javascript",
        "r": "r",
        "bash": "bash",
        "sh": "bash",
    }

    @staticmethod
    def _extract_java_class_name(code: str) -> str:
        public_match = re.search(r"\bpublic\s+class\s+([A-Za-z_][A-Za-z0-9_]*)", code)
        if public_match:
            return public_match.group(1)
        class_match = re.search(r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)", code)
        if class_match:
            return class_match.group(1)
        return "Main"

    @staticmethod
    async def _close_sandbox(sandbox: Any) -> None:
        if sandbox is None:
            return
        try:
            if hasattr(sandbox, "kill"):
                await asyncio.wait_for(sandbox.kill(), timeout=5.0)
            elif hasattr(sandbox, "close"):
                await asyncio.wait_for(sandbox.close(), timeout=5.0)
        except Exception as close_err:
            print(f"[Sandbox Close] Error closing sandbox: {close_err}")

    async def execute_code(
        self,
        code: str,
        language: str = "python",
        start_cmd: Optional[str] = None,
        timeout_seconds: int = 30,
    ) -> Dict[str, Any]:
        """
        Spins up an asynchronous E2B Code Interpreter sandbox to execute translated code.
        Supports Python, JavaScript, R, Bash, and compiled Java (via javac/java).
        Unsupported languages return verification_status='not verified' without falling back to Python.
        """
        api_key = self.api_key or os.getenv("E2B_API_KEY")
        lang_lower = (language or "").lower().strip()

        is_java = lang_lower == "java"
        kernel_lang = self.SUPPORTED_KERNEL_LANGUAGES.get(lang_lower)

        # Never fall back to Python for unsupported languages
        if not is_java and kernel_lang is None:
            return {
                "success": True,
                "verified": False,
                "verification_status": "not verified",
                "stdout": "",
                "stderr": "",
                "error": None,
                "execution_time": 0.0,
                "preview_url": None,
            }

        # Check if E2B SDK is available and configured
        try:
            from e2b_code_interpreter import AsyncSandbox  # type: ignore
        except ImportError:
            return {
                "success": False,
                "verified": False,
                "verification_status": "error",
                "stdout": "",
                "stderr": "e2b-code-interpreter package is not installed or available.",
                "error": "DependencyNotFoundError: e2b-code-interpreter",
                "execution_time": 0.0,
                "preview_url": None,
            }

        start_time = time.time()
        stdout_parts = []
        stderr_parts = []
        error_msg: Optional[str] = None
        is_success = False
        preview_url: Optional[str] = None
        exec_code = code
        sandbox = None

        try:
            sandbox_kwargs = {}
            if api_key:
                sandbox_kwargs["api_key"] = api_key

            sandbox = await asyncio.wait_for(
                AsyncSandbox.create(**sandbox_kwargs),
                timeout=min(float(timeout_seconds), 25.0),
            )

            if is_java:
                # Verify JDK (javac) exists in the sandbox
                jdk_check = await asyncio.wait_for(
                    sandbox.commands.run("javac -version"),
                    timeout=10.0,
                )
                if getattr(jdk_check, "exit_code", 1) != 0:
                    jdk_err = (getattr(jdk_check, "stderr", "") or getattr(jdk_check, "stdout", "") or "javac not found").strip()
                    error_msg = f"EnvironmentError: JDK (javac) is not available in sandbox: {jdk_err}"
                    stderr_parts.append(error_msg)
                    is_success = False
                else:
                    class_name = self._extract_java_class_name(exec_code)
                    java_file = f"{class_name}.java"
                    await asyncio.wait_for(sandbox.files.write(java_file, exec_code), timeout=10.0)

                    compile_res = await asyncio.wait_for(
                        sandbox.commands.run(f"javac {java_file}"),
                        timeout=float(timeout_seconds),
                    )
                    if getattr(compile_res, "stdout", ""):
                        stdout_parts.append(compile_res.stdout.strip())
                    if getattr(compile_res, "stderr", ""):
                        stderr_parts.append(compile_res.stderr.strip())

                    if getattr(compile_res, "exit_code", 1) != 0:
                        comp_err = (getattr(compile_res, "stderr", "") or getattr(compile_res, "stdout", "") or "javac compilation failed").strip()
                        error_msg = f"CompilationError: {comp_err}"
                        is_success = False
                    else:
                        run_res = await asyncio.wait_for(
                            sandbox.commands.run(f"java {class_name}"),
                            timeout=float(timeout_seconds),
                        )
                        if getattr(run_res, "stdout", ""):
                            stdout_parts.append(run_res.stdout.strip())
                        if getattr(run_res, "stderr", ""):
                            stderr_parts.append(run_res.stderr.strip())

                        if getattr(run_res, "exit_code", 1) != 0:
                            run_err = (getattr(run_res, "stderr", "") or getattr(run_res, "stdout", "") or f"java exited with code {run_res.exit_code}").strip()
                            error_msg = f"RuntimeError: {run_err}"
                            is_success = False
                        else:
                            is_success = True
            else:
                execution = await asyncio.wait_for(
                    sandbox.run_code(
                        exec_code,
                        language=kernel_lang,
                        timeout=timeout_seconds,
                    ),
                    timeout=float(timeout_seconds) + 5.0,
                )

                # Extract stdout logs
                if hasattr(execution, "logs") and execution.logs:
                    if hasattr(execution.logs, "stdout") and execution.logs.stdout:
                        stdout_parts.extend(execution.logs.stdout)
                    if hasattr(execution.logs, "stderr") and execution.logs.stderr:
                        stderr_parts.extend(execution.logs.stderr)

                # Extract direct execution error object
                if hasattr(execution, "error") and execution.error:
                    err_obj = execution.error
                    error_name = getattr(err_obj, "name", "ExecutionError")
                    error_value = getattr(err_obj, "value", str(err_obj))
                    error_trace = getattr(err_obj, "traceback", "")
                    error_msg = f"{error_name}: {error_value}\n{error_trace}".strip()
                    is_success = False
                elif stderr_parts:
                    combined_stderr = "\n".join(stderr_parts).strip()
                    if not stdout_parts and combined_stderr:
                        error_msg = combined_stderr
                        is_success = False
                    else:
                        is_success = True
                else:
                    is_success = True

        except asyncio.TimeoutError:
            error_msg = f"TimeoutError: Sandbox execution timed out after {timeout_seconds}s"
            stderr_parts.append(error_msg)
            is_success = False
        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            stderr_parts.append(error_msg)
            is_success = False
        finally:
            await self._close_sandbox(sandbox)

        execution_duration = round(time.time() - start_time, 3)

        return {
            "success": is_success and not bool(error_msg),
            "verified": is_success and not bool(error_msg),
            "verification_status": "verified" if (is_success and not bool(error_msg)) else "failed",
            "stdout": "\n".join([p for p in stdout_parts if p]).strip(),
            "stderr": "\n".join([p for p in stderr_parts if p]).strip(),
            "error": error_msg,
            "execution_time": execution_duration,
            "preview_url": preview_url,
        }

