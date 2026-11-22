"""Conversation history persistence for IntelliDesk."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import CONFIG


@dataclass
class ChatMessage:
    id: str
    role: str  # 'user' | 'assistant'
    content: str
    mode: str = "both"  # 'grounded' | 'generative' | 'both'
    grounded_answer: dict[str, Any] | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class Conversation:
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[ChatMessage] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [asdict(m) for m in self.messages],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Conversation":
        messages = [
            ChatMessage(
                id=m["id"],
                role=m["role"],
                content=m["content"],
                mode=m.get("mode", "both"),
                grounded_answer=m.get("grounded_answer"),
                citations=m.get("citations", []),
                timestamp=m.get("timestamp", ""),
            )
            for m in data.get("messages", [])
        ]
        return cls(
            id=data["id"],
            title=data.get("title", "New Conversation"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            messages=messages,
        )


class ConversationStore:
    """Manages chat conversations and their persistence to disk."""

    def __init__(self, filepath: Path | str | None = None):
        self.filepath = Path(
            filepath or (CONFIG.storage.documents_dir / "conversations.json")
        ).resolve()
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self.conversations: dict[str, Conversation] = {}
        self._load()

    def _load(self) -> None:
        if self.filepath.exists():
            try:
                data = json.loads(self.filepath.read_text(encoding="utf-8"))
                for item in data.get("conversations", []):
                    conv = Conversation.from_dict(item)
                    self.conversations[conv.id] = conv
            except Exception:
                self.conversations = {}

    def _save(self) -> None:
        data = {
            "conversations": [c.to_dict() for c in self.conversations.values()]
        }
        temp_file = self.filepath.with_suffix(".tmp")
        temp_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_file.replace(self.filepath)

    def create_conversation(self, title: str = "New Conversation") -> Conversation:
        cid = uuid.uuid4().hex[:10]
        now = datetime.now(timezone.utc).isoformat()
        conv = Conversation(id=cid, title=title, created_at=now, updated_at=now)
        self.conversations[cid] = conv
        self._save()
        return conv

    def get_conversation(self, cid: str) -> Conversation | None:
        return self.conversations.get(cid)

    def list_conversations(self) -> list[dict[str, Any]]:
        sorted_convs = sorted(
            self.conversations.values(), key=lambda c: c.updated_at, reverse=True
        )
        return [
            {
                "id": c.id,
                "title": c.title,
                "created_at": c.created_at,
                "updated_at": c.updated_at,
                "message_count": len(c.messages),
            }
            for c in sorted_convs
        ]

    def add_message(
        self,
        cid: str,
        role: str,
        content: str,
        mode: str = "both",
        grounded_answer: dict[str, Any] | None = None,
        citations: list[dict[str, Any]] | None = None,
    ) -> ChatMessage:
        conv = self.get_conversation(cid)
        if not conv:
            conv = self.create_conversation(title=content[:30] if role == "user" else "New Conversation")
            cid = conv.id

        mid = uuid.uuid4().hex[:8]
        now = datetime.now(timezone.utc).isoformat()
        msg = ChatMessage(
            id=mid,
            role=role,
            content=content,
            mode=mode,
            grounded_answer=grounded_answer,
            citations=citations or [],
            timestamp=now,
        )
        conv.messages.append(msg)
        conv.updated_at = now
        if len(conv.messages) == 1 and role == "user":
            conv.title = content[:35] + ("..." if len(content) > 35 else "")

        self._save()
        return msg

    def delete_conversation(self, cid: str) -> bool:
        if cid in self.conversations:
            del self.conversations[cid]
            self._save()
            return True
        return False
