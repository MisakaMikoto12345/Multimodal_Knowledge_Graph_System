"""RDF / OWL exporter — export Neo4j knowledge graph to standard RDF formats."""

from __future__ import annotations

import json
import logging
from io import StringIO
from typing import Any
from xml.sax.saxutils import escape as xml_escape

logger = logging.getLogger(__name__)

_DEFAULT_NS = "http://mkg.example.org/ontology#"
_RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
_RDFS_NS = "http://www.w3.org/2000/01/rdf-schema#"
_OWL_NS = "http://www.w3.org/2002/07/owl#"
_XSD_NS = "http://www.w3.org/2001/XMLSchema#"


class RDFExporter:
    """Export knowledge graph data to RDF/XML or Turtle format."""

    def __init__(self, graphiti, namespace: str = _DEFAULT_NS):
        self.graphiti = graphiti
        self.ns = namespace

    async def export_rdf_xml(self, group_ids: list[str] | None = None) -> str:
        """Export graph to RDF/XML string."""
        nodes, edges = await self._fetch_graph_data(group_ids)
        buf = StringIO()
        buf.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        buf.write(f'<rdf:RDF xmlns:rdf="{_RDF_NS}"\n')
        buf.write(f'         xmlns:rdfs="{_RDFS_NS}"\n')
        buf.write(f'         xmlns:owl="{_OWL_NS}"\n')
        buf.write(f'         xmlns:xsd="{_XSD_NS}"\n')
        buf.write(f'         xmlns:mkg="{self.ns}">\n\n')

        for node in nodes:
            uri = f"{self.ns}entity/{node['uuid']}"
            labels = node.get("labels", [])
            rdf_type = labels[0] if labels else "Entity"
            buf.write(f'  <rdf:Description rdf:about="{xml_escape(uri)}">\n')
            buf.write(f'    <rdf:type rdf:resource="{self.ns}{xml_escape(rdf_type)}"/>\n')
            buf.write(f'    <rdfs:label>{xml_escape(node.get("name", ""))}</rdfs:label>\n')
            if node.get("summary"):
                buf.write(f'    <rdfs:comment>{xml_escape(node["summary"])}</rdfs:comment>\n')
            buf.write(f'    <mkg:group_id>{xml_escape(node.get("group_id", ""))}</mkg:group_id>\n')
            buf.write('  </rdf:Description>\n\n')

        for edge in edges:
            src_uri = f"{self.ns}entity/{edge['source_uuid']}"
            tgt_uri = f"{self.ns}entity/{edge['target_uuid']}"
            edge_uri = f"{self.ns}edge/{edge['uuid']}"
            rel_name = edge.get("name", "RELATES_TO").replace(" ", "_")

            buf.write(f'  <rdf:Description rdf:about="{xml_escape(edge_uri)}">\n')
            buf.write(f'    <rdf:type rdf:resource="{self.ns}Relationship"/>\n')
            buf.write(f'    <mkg:subject rdf:resource="{xml_escape(src_uri)}"/>\n')
            buf.write(f'    <mkg:predicate>{xml_escape(rel_name)}</mkg:predicate>\n')
            buf.write(f'    <mkg:object rdf:resource="{xml_escape(tgt_uri)}"/>\n')
            if edge.get("fact"):
                buf.write(f'    <mkg:fact>{xml_escape(edge["fact"])}</mkg:fact>\n')
            if edge.get("valid_at"):
                buf.write(f'    <mkg:valid_at rdf:datatype="{_XSD_NS}dateTime">'
                          f'{xml_escape(str(edge["valid_at"]))}</mkg:valid_at>\n')
            if edge.get("invalid_at"):
                buf.write(f'    <mkg:invalid_at rdf:datatype="{_XSD_NS}dateTime">'
                          f'{xml_escape(str(edge["invalid_at"]))}</mkg:invalid_at>\n')
            buf.write('  </rdf:Description>\n\n')

            buf.write(f'  <rdf:Description rdf:about="{xml_escape(src_uri)}">\n')
            buf.write(f'    <mkg:{xml_escape(rel_name)} rdf:resource="{xml_escape(tgt_uri)}"/>\n')
            buf.write('  </rdf:Description>\n\n')

        buf.write('</rdf:RDF>\n')
        return buf.getvalue()

    async def export_turtle(self, group_ids: list[str] | None = None) -> str:
        """Export graph to Turtle (TTL) format."""
        nodes, edges = await self._fetch_graph_data(group_ids)
        buf = StringIO()
        buf.write(f"@prefix mkg: <{self.ns}> .\n")
        buf.write(f"@prefix rdf: <{_RDF_NS}> .\n")
        buf.write(f"@prefix rdfs: <{_RDFS_NS}> .\n")
        buf.write(f"@prefix xsd: <{_XSD_NS}> .\n\n")

        for node in nodes:
            uri = f"mkg:entity_{node['uuid'].replace('-', '_')}"
            labels = node.get("labels", [])
            rdf_type = labels[0] if labels else "Entity"
            buf.write(f"{uri} a mkg:{rdf_type} ;\n")
            buf.write(f'    rdfs:label "{self._ttl_escape(node.get("name", ""))}" ;\n')
            if node.get("summary"):
                buf.write(f'    rdfs:comment "{self._ttl_escape(node["summary"])}" ;\n')
            buf.write(f'    mkg:group_id "{self._ttl_escape(node.get("group_id", ""))}" .\n\n')

        for edge in edges:
            src = f"mkg:entity_{edge['source_uuid'].replace('-', '_')}"
            tgt = f"mkg:entity_{edge['target_uuid'].replace('-', '_')}"
            rel = edge.get("name", "relates_to").replace(" ", "_")
            buf.write(f"{src} mkg:{self._ttl_escape(rel)} {tgt} .\n")

        return buf.getvalue()

    async def export_json_ld(self, group_ids: list[str] | None = None) -> str:
        """Export graph to JSON-LD format."""
        nodes, edges = await self._fetch_graph_data(group_ids)

        context = {
            "mkg": self.ns,
            "rdfs": _RDFS_NS,
            "name": "rdfs:label",
            "summary": "rdfs:comment",
        }

        graph_items = []
        for node in nodes:
            labels = node.get("labels", [])
            item: dict[str, Any] = {
                "@id": f"{self.ns}entity/{node['uuid']}",
                "@type": f"mkg:{labels[0]}" if labels else "mkg:Entity",
                "name": node.get("name", ""),
            }
            if node.get("summary"):
                item["summary"] = node["summary"]
            graph_items.append(item)

        for edge in edges:
            rel = edge.get("name", "RELATES_TO").replace(" ", "_")
            item = {
                "@id": f"{self.ns}edge/{edge['uuid']}",
                "@type": "mkg:Relationship",
                "mkg:subject": {"@id": f"{self.ns}entity/{edge['source_uuid']}"},
                "mkg:predicate": rel,
                "mkg:object": {"@id": f"{self.ns}entity/{edge['target_uuid']}"},
            }
            if edge.get("fact"):
                item["mkg:fact"] = edge["fact"]
            graph_items.append(item)

        doc = {"@context": context, "@graph": graph_items}
        return json.dumps(doc, ensure_ascii=False, indent=2)

    async def _fetch_graph_data(
        self, group_ids: list[str] | None,
    ) -> tuple[list[dict], list[dict]]:
        driver = self.graphiti.driver
        gid_clause = "WHERE n.group_id IN $group_ids" if group_ids else ""
        gid_params: dict[str, Any] = {"group_ids": group_ids} if group_ids else {}

        node_records, _, _ = await driver.execute_query(
            f"""
            MATCH (n:Entity)
            {gid_clause}
            RETURN n.uuid AS uuid, n.name AS name, n.summary AS summary,
                   n.group_id AS group_id, labels(n) AS labels
            """,
            **gid_params,
            routing_="r",
        )

        edge_gid = "WHERE e.group_id IN $group_ids" if group_ids else ""
        edge_records, _, _ = await driver.execute_query(
            f"""
            MATCH (a:Entity)-[e:RELATES_TO]->(b:Entity)
            {edge_gid}
            RETURN e.uuid AS uuid, a.uuid AS source_uuid, b.uuid AS target_uuid,
                   e.name AS name, e.fact AS fact,
                   e.valid_at AS valid_at, e.invalid_at AS invalid_at,
                   e.group_id AS group_id
            """,
            **gid_params,
            routing_="r",
        )

        nodes = [dict(r) for r in node_records]
        edges = [dict(r) for r in edge_records]
        return nodes, edges

    @staticmethod
    def _ttl_escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
