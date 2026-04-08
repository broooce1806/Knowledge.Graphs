"""
GraphDB REST API client — uploads ontology (Turtle) and instance data
(N-Quads) to an Ontotext GraphDB repository.
"""

import os
import logging
import httpx

logger = logging.getLogger(__name__)


def _base_url() -> str:
    return os.environ.get("GRAPHDB_URL", "http://host.docker.internal:7200")


def _repo() -> str:
    return os.environ.get("GRAPHDB_REPOSITORY", "graph-rag")


def _auth() -> httpx.BasicAuth | None:
    """Return BasicAuth if credentials are configured, else None."""
    user = os.environ.get("GRAPHDB_USERNAME", "")
    pwd = os.environ.get("GRAPHDB_PASSWORD", "")
    if user and pwd:
        return httpx.BasicAuth(user, pwd)
    return None


def _statements_url() -> str:
    return f"{_base_url()}/repositories/{_repo()}/statements"


def upload_turtle(ttl_content: str, graph_iri: str | None = None) -> dict:
    """
    Upload Turtle content to GraphDB.

    Parameters
    ----------
    ttl_content : serialized Turtle string
    graph_iri   : optional named graph to load into

    Returns
    -------
    {"status": "ok", "graph": graph_iri or "default"}
    """
    headers = {"Content-Type": "text/turtle"}
    params = {}
    if graph_iri:
        params["context"] = f"<{graph_iri}>"

    logger.info("Uploading Turtle to GraphDB (%d bytes)", len(ttl_content))

    resp = httpx.post(
        _statements_url(),
        headers=headers,
        params=params,
        content=ttl_content.encode("utf-8"),
        auth=_auth(),
        timeout=60.0,
    )
    resp.raise_for_status()

    return {"status": "ok", "graph": graph_iri or "default"}


def upload_nquads(nq_content: str) -> dict:
    """
    Upload N-Quads content to GraphDB.
    Named graphs are embedded within the N-Quads themselves.

    Returns
    -------
    {"status": "ok"}
    """
    headers = {"Content-Type": "application/n-quads"}

    logger.info("Uploading N-Quads to GraphDB (%d bytes)", len(nq_content))

    resp = httpx.post(
        _statements_url(),
        headers=headers,
        content=nq_content.encode("utf-8"),
        auth=_auth(),
        timeout=60.0,
    )
    resp.raise_for_status()

    return {"status": "ok"}


def get_graph_turtle(graph_iri: str) -> str:
    """
    Retrieve all statements in a named graph as Turtle format.
    """
    headers = {"Accept": "text/turtle"}
    params = {"context": f"<{graph_iri}>"}

    logger.info("Retrieving graph as Turtle: %s", graph_iri)

    resp = httpx.get(
        _statements_url(),
        headers=headers,
        params=params,
        auth=_auth(),
        timeout=30.0,
    )
    resp.raise_for_status()

    return resp.text


def clear_graph(graph_iri: str) -> dict:
    """
    Delete all statements in a named graph.
    """
    params = {"context": f"<{graph_iri}>"}

    logger.info("Clearing graph: %s", graph_iri)

    resp = httpx.delete(
        _statements_url(),
        params=params,
        auth=_auth(),
        timeout=30.0,
    )
    resp.raise_for_status()

    return {"status": "cleared", "graph": graph_iri}


def sparql_query(query: str) -> dict:
    """
    Run a SPARQL SELECT query and return the JSON results.
    """
    url = f"{_base_url()}/repositories/{_repo()}"
    headers = {"Accept": "application/sparql-results+json"}
    params = {"query": query}

    resp = httpx.get(url, headers=headers, params=params, auth=_auth(), timeout=30.0)
    resp.raise_for_status()

    return resp.json()


def health_check() -> dict:
    """
    Check if GraphDB is reachable and the repository exists.
    """
    try:
        url = f"{_base_url()}/repositories/{_repo()}/size"
        resp = httpx.get(url, auth=_auth(), timeout=10.0)
        resp.raise_for_status()
        return {"status": "ok", "triple_count": int(resp.text.strip())}
    except Exception as e:
        return {"status": "error", "detail": str(e)}
