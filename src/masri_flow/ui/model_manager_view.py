"""Model Manager UI: one row per local model (download / cancel / resume / delete / use) plus the
optional GPU runtime pack. Lives on the UI thread; download threads report through UiHost.post."""

from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from masri_flow.config import MODELS, ModelSpec
from masri_flow.local import model_manager as mm
from masri_flow.local import runtime_pack as rp
from masri_flow.local.model_manager import ModelManager, ModelState
from masri_flow.local.runtime_pack import GpuRuntimePack, PackState
from masri_flow.ui import theme
from masri_flow.ui.host import UiHost


def _mb(n: int) -> str:
    return f"{n / 1_048_576:,.0f} MB" if n < 1024**3 else f"{n / 1024**3:.2f} GB"


class ModelManagerView(ctk.CTkFrame):
    def __init__(
        self,
        master: ctk.CTkBaseClass,
        host: UiHost,
        manager: ModelManager,
        selected: ctk.StringVar,
        active_model: Callable[[], str | None],
    ) -> None:
        super().__init__(master, fg_color="transparent")
        self._host = host
        self._manager = manager
        self._selected = selected
        self._active_model = active_model
        self._rows: dict[str, dict[str, ctk.CTkBaseClass]] = {}
        self.grid_columnconfigure(0, weight=1)
        for row, spec in enumerate(MODELS.values()):
            self._build_row(spec, row)
        self._listener = lambda model_id, state: self._host.post(lambda: self._show(model_id, state))
        manager.add_listener(self._listener)
        self.bind("<Destroy>", lambda e: e.widget is self and manager.remove_listener(self._listener))
        self.refresh()

    def _build_row(self, spec: ModelSpec, row: int) -> None:
        box = theme.card(self, bg=theme.CANVAS_BG, border_color=theme.SUBTLE_BORDER, border_width=1, radius=12)
        box.grid(row=row, column=0, sticky="we", pady=4)
        box.grid_columnconfigure(0, weight=1)

        radio = ctk.CTkRadioButton(
            box,
            text=spec.label,
            variable=self._selected,
            value=spec.id,
            text_color=theme.INK,
            text_color_disabled=theme.DISABLED_FG,
            fg_color=theme.CORAL,
            hover_color=theme.CORAL_HOVER,
            border_color=theme.CARD_BORDER,
            font=theme.font(13, "bold"),
        )
        radio.grid(row=0, column=0, sticky="w", padx=12, pady=(10, 0))

        status = ctk.CTkLabel(box, text="", text_color=theme.MUTED, font=theme.font(12, "bold"))
        status.grid(row=0, column=1, sticky="e", padx=8, pady=(10, 0))

        primary = theme.primary_button(box, "", width=94, height=32)
        primary.grid(row=0, column=2, padx=(0, 6), pady=(10, 0))

        secondary = theme.secondary_button(box, "Delete", width=76, height=32)
        secondary.grid(row=0, column=3, padx=(0, 12), pady=(10, 0))

        ctk.CTkLabel(
            box,
            text=f"Accuracy: {spec.accuracy}  ·  Speed: {spec.speed}  ·  {spec.size_mb:,} MB",
            text_color=theme.MUTED,
            font=theme.font(12),
            anchor="w",
        ).grid(row=1, column=0, columnspan=4, sticky="w", padx=40, pady=(0, 8))

        progress = theme.progress_bar(box)
        progress.set(0)

        self._rows[spec.id] = {
            "box": box,
            "radio": radio,
            "status": status,
            "primary": primary,
            "secondary": secondary,
            "progress": progress,
        }

    def refresh(self) -> None:
        for model_id in MODELS:
            self._show(model_id, self._manager.state(model_id))

    def _show(self, model_id: str, state: ModelState) -> None:
        if not self.winfo_exists():
            return
        row = self._rows[model_id]
        box, status, primary, secondary, progress, radio = (
            row["box"], row["status"], row["primary"], row["secondary"], row["progress"], row["radio"]
        )
        in_use = model_id == self._active_model()
        is_selected = self._selected.get() == model_id
        radio.configure(state="normal" if state.status == mm.DOWNLOADED else "disabled")
        show_progress = state.status in (mm.DOWNLOADING, mm.PAUSED, mm.ERROR) and state.total_bytes > 0

        # Subtle lavender highlight when active/selected
        if state.status == mm.DOWNLOADED and (in_use or is_selected):
            box.configure(fg_color=theme.PASTEL_LAVENDER_SOFT, border_color=theme.CARD_BORDER)
        else:
            box.configure(fg_color=theme.CANVAS_BG, border_color=theme.SUBTLE_BORDER)

        if state.status == mm.DOWNLOADED:
            status.configure(text="In use ✓" if in_use else "Downloaded ✓", text_color=theme.OK)
            primary.configure(
                text="Selected" if is_selected else "Use",
                fg_color=theme.INK if is_selected else theme.CORAL,
                hover_color=theme.INK_HOVER if is_selected else theme.CORAL_HOVER,
                state="disabled" if is_selected else "normal",
                command=lambda: self._selected.set(model_id) or self.refresh(),
            )
            secondary.configure(
                text="Delete",
                state="disabled" if in_use else "normal",
                command=lambda: self._manager.delete(model_id),
            )
        elif state.status == mm.DOWNLOADING:
            status.configure(
                text=f"{state.fraction:.0%} · {_mb(state.downloaded_bytes)} / {_mb(state.total_bytes)}",
                text_color=theme.INK,
            )
            primary.configure(
                text="Cancel",
                fg_color=theme.INK,
                hover_color=theme.INK_HOVER,
                state="normal",
                command=lambda: self._manager.cancel(model_id),
            )
            secondary.configure(text="Delete", state="disabled")
        elif state.status in (mm.PAUSED, mm.ERROR):
            text = f"Paused at {state.fraction:.0%}" if state.status == mm.PAUSED else f"Failed: {state.error[:48]}"
            status.configure(text=text, text_color=theme.WARN if state.status == mm.PAUSED else theme.ERR)
            primary.configure(
                text="Resume",
                fg_color=theme.CORAL,
                hover_color=theme.CORAL_HOVER,
                state="normal",
                command=lambda: self._manager.start_download(model_id),
            )
            secondary.configure(text="Delete", state="normal", command=lambda: self._manager.delete(model_id))
        else:
            status.configure(text="Not downloaded", text_color=theme.MUTED)
            primary.configure(
                text="Download",
                fg_color=theme.CORAL,
                hover_color=theme.CORAL_HOVER,
                state="normal",
                command=lambda: self._manager.start_download(model_id),
            )
            secondary.configure(text="Delete", state="disabled")

        if show_progress:
            progress.set(state.fraction)
            progress.grid(row=2, column=0, columnspan=4, sticky="we", padx=40, pady=(0, 10))
        else:
            progress.grid_remove()


class GpuRuntimeView(ctk.CTkFrame):
    """Status + download controls for the on-demand CUDA libraries."""

    def __init__(self, master: ctk.CTkBaseClass, host: UiHost, pack: GpuRuntimePack) -> None:
        super().__init__(
            master,
            fg_color=theme.PASTEL_SKY_SOFT,
            border_color=theme.CARD_BORDER,
            border_width=1,
            corner_radius=12,
        )
        self._host = host
        self._pack = pack
        self.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self,
            text="GPU runtime (NVIDIA CUDA libraries)",
            text_color=theme.INK,
            font=theme.font(13, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(10, 0))

        self._status = ctk.CTkLabel(self, text="", text_color=theme.MUTED, font=theme.font(12, "bold"))
        self._status.grid(row=0, column=1, sticky="e", padx=8, pady=(10, 0))

        self._primary = theme.primary_button(self, "", width=94, height=32)
        self._primary.grid(row=0, column=2, padx=(0, 6), pady=(10, 0))

        self._secondary = theme.secondary_button(self, "Remove", width=80, height=32)
        self._secondary.grid(row=0, column=3, padx=(0, 12), pady=(10, 0))

        ctk.CTkLabel(
            self,
            text="Needed only to run local models on the GPU (~1.2 GB download, ~1.8 GB on disk).",
            text_color=theme.MUTED,
            font=theme.font(12),
            anchor="w",
        ).grid(row=1, column=0, columnspan=4, sticky="w", padx=14, pady=(0, 10))

        self._progress = theme.progress_bar(self)
        self._listener = lambda state: self._host.post(lambda: self._show(state))
        pack.add_listener(self._listener)
        self.bind("<Destroy>", lambda e: e.widget is self and pack.remove_listener(self._listener))
        self._show(pack.state())

    def _show(self, state: PackState) -> None:
        if not self.winfo_exists():
            return
        if state.status == rp.INSTALLED:
            source = "bundled with Python packages" if state.source == "pip" else "installed"
            self._status.configure(text=f"Ready ✓ ({source})", text_color=theme.OK)
            self._primary.configure(text="Installed", state="disabled", fg_color=theme.INK)
            self._secondary.configure(
                state="normal" if state.source == "pack" else "disabled",
                command=self._pack.remove,
            )
        elif state.status in (rp.DOWNLOADING, rp.EXTRACTING):
            label = "Installing…" if state.status == rp.EXTRACTING else (
                f"{state.fraction:.0%} · {_mb(state.downloaded_bytes)} / {_mb(state.total_bytes)}")
            self._status.configure(text=label, text_color=theme.INK)
            self._primary.configure(
                text="Cancel",
                fg_color=theme.INK,
                hover_color=theme.INK_HOVER,
                command=self._pack.cancel,
                state="disabled" if state.status == rp.EXTRACTING else "normal",
            )
            self._secondary.configure(state="disabled")
        elif state.status in (rp.PAUSED, rp.ERROR):
            text = f"Paused at {state.fraction:.0%}" if state.status == rp.PAUSED else f"Failed: {state.error[:48]}"
            self._status.configure(text=text, text_color=theme.WARN if state.status == rp.PAUSED else theme.ERR)
            self._primary.configure(
                text="Resume",
                fg_color=theme.CORAL,
                hover_color=theme.CORAL_HOVER,
                state="normal",
                command=self._pack.start_install,
            )
            self._secondary.configure(state="normal", command=self._pack.remove)
        else:
            self._status.configure(text="Not installed (CPU only)", text_color=theme.WARN)
            self._primary.configure(
                text="Download",
                fg_color=theme.CORAL,
                hover_color=theme.CORAL_HOVER,
                state="normal",
                command=self._pack.start_install,
            )
            self._secondary.configure(state="disabled")

        if state.status in (rp.DOWNLOADING, rp.PAUSED, rp.ERROR) and state.total_bytes:
            self._progress.set(state.fraction)
            self._progress.grid(row=2, column=0, columnspan=4, sticky="we", padx=14, pady=(0, 10))
        else:
            self._progress.grid_remove()
