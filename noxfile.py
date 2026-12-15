import nox

reuse_venv = False


@nox.session(python="3.13", venv_backend="uv", reuse_venv=reuse_venv)
def lint(session):
    session.install(".", "--group", "lint")
    session.run("ruff", "check", "pyEvalData/", "test/")


@nox.session(python=["3.10", "3.11", "3.12", "3.13", "3.14"], venv_backend="uv",
             reuse_venv=reuse_venv)
def tests(session):
    session.install(".", "--group", "test")
    session.run("pytest", "test/")


@nox.session(venv_backend="uv", reuse_venv=reuse_venv)
def coverage(session):
    session.install(".", "--group", "test")
    session.run("pytest", "--cov=pyEvalData", "--cov-report=term-missing:skip-covered", "test/")


@nox.session(venv_backend="uv", python="3.13", reuse_venv=reuse_venv)
def docs(session):
    session.install(".[docs]")
    session.run("make", "--directory", "./docs", "html", external=True)
