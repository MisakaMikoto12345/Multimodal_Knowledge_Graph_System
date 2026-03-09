"""Quality control API routes."""

from __future__ import annotations

from fastapi import APIRouter

from api.deps import get_quality_checker
from api.models.quality import (
    FixSummariesRequest,
    FixOrphansRequest,
    QualityCheckRequest,
    QualityIssueResponse,
    QualityReportResponse,
)

router = APIRouter()


@router.post("/check", response_model=QualityReportResponse)
async def run_quality_check(req: QualityCheckRequest):
    checker = await get_quality_checker()
    report = await checker.run_full_check(group_ids=req.group_ids)
    summary = report.summary()
    issues = [
        QualityIssueResponse(
            issue_type=i.issue_type,
            severity=i.severity,
            entity_uuid=i.entity_uuid,
            entity_name=i.entity_name,
            description=i.description,
            suggestion=i.suggestion,
        )
        for i in report.issues
    ]
    return QualityReportResponse(
        total_nodes=summary["total_nodes"],
        total_edges=summary["total_edges"],
        total_episodes=summary["total_episodes"],
        quality_score=summary["quality_score"],
        issues_total=summary["issues_total"],
        errors=summary["errors"],
        warnings=summary["warnings"],
        info=summary["info"],
        by_type=summary["by_type"],
        issues=issues,
    )


@router.post("/fix-orphans")
async def fix_orphans(req: FixOrphansRequest):
    checker = await get_quality_checker()
    count = await checker.fix_orphan_nodes(group_ids=req.group_ids, dry_run=req.dry_run)
    return {
        "dry_run": req.dry_run,
        "affected_count": count,
        "message": f"{'Would affect' if req.dry_run else 'Deleted'} {count} orphan nodes",
    }


@router.post("/fix-summaries")
async def fix_missing_summaries(req: FixSummariesRequest):
    checker = await get_quality_checker()
    count = await checker.fix_missing_summaries(group_ids=req.group_ids, dry_run=req.dry_run)
    return {
        "dry_run": req.dry_run,
        "affected_count": count,
        "message": f"{'Would affect' if req.dry_run else 'Updated'} {count} entity summaries",
    }
