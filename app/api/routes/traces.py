from fastapi import APIRouter, Depends, HTTPException
from app.dependencies import get_tracer
from typing import List, Dict, Any

router = APIRouter(prefix="/traces", tags=["observability"])

@router.get("/{task_id}", response_model=List[Dict[str, Any]])
async def get_traces(task_id: str, tracer=Depends(get_tracer)):
    traces = await tracer.get_traces(task_id)
    if not traces:
        raise HTTPException(status_code=404, detail=f"no traces for {task_id}")
    return traces

@router.get("/", response_model=List[str])
async def list_traced_tasks(tracer=Depends(get_tracer)):
    return await tracer.get_all_tasks()
