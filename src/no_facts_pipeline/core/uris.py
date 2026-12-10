"""IRIs and namespaces of NS4KGE V3."""

from rdflib import Namespace

CORE = Namespace("https://w3id.org/ns4kge/core#")
KGE = Namespace("https://w3id.org/ns4kge/kge#")
ID = Namespace("https://w3id.org/ns4kge/id/")
BIBO = Namespace("http://purl.org/ontology/bibo/")
VOID = Namespace("http://rdfs.org/ns/void#")

ONTOLOGY_IRI = "https://w3id.org/ns4kge/core"
KGE_MODULE_IRI = "https://w3id.org/ns4kge/kge"
KG_IRI = "https://w3id.org/ns4kge/kg"
KG_VERSION = "3.0.0"
KG_ID_BASE = str(ID)


def iri(kind: str, *parts: str):
    """ID IRI such as id:kge-model/transe or id:configuration/a004/1f3c..."""
    return ID[f"{kind}/" + "/".join(parts)]
