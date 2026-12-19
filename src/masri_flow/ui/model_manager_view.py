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
from masri_flow.ui.host import UiHost

OK = "#22C55E"
WARN = "#F59E0B"
ERR = "#F43F5E"
MUTED = "#9AA4B8"
BLUE = ("#3B8ED0", "#1F6AA5")
GREY = "gray30"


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
        box = ctk.CTkFrame(self)
        box.grid(row=row, column=0, sticky="we", pady=3)
        box.grid_columnconfigure(0, weight=1)
        radio = ctk.CTkRadioButton(box, text=spec.label, variable=self._selected, value=spec.id)
        radio.grid(row=0, column=0, sticky="w", padx=10, pady=(8, 0))
        status = ctk.CTkLabel(box, text="", text_color=MUTED)
        status.grid(row=0, column=1, sticky="e", padx=6, pady=(8, 0))
        primary = ctk.CTkButton(box, text="", width=92)
        primary.grid(row=0, column=2, padx=(0, 6), pady=(8, 0))
        secondary = ctk.CTkButton(box, text="Delete", width=72, fg_color=GREY)
        secondary.grid(row=0, column=3, padx=(0, 10), pady=(8, 0))
        ctk.CTkLabel(
            box,
            text=f"Accuracy: {spec.accuracy}  ·  Speed: {spec.speed}  ·  {spec.size_mb:,} MB",
            text_color=MUTED, anchor="w",
        ).grid(row=1, column=0, columnspan=4, sticky="w", padx=38, pady=(0, 6))
        progress = ctk.CTkProgressBar(box, height=6)
        progress.set(0)
        self._rows[spec.id] = {"radio": radio, "status": status, "primary": primary,
                               "secondary": secondary, "progress": progress}

    def refresh(self) -> None:
        for model_id in MODELS:
            self._show(model_id, self._manager.state(model_id))

    def _show(self, model_id: str, state: ModelState) -> None:
        if not self.winfo_exists():
            return
        row = self._rows[model_id]
        status, primary, secondary, progress, radio = (
            row["status"], row["primary"], row["secondary"], row["progress"], row["radio"]
        )
        in_use = model_id == self._active_model()
        radio.configure(state="normal" if state.status == mm.DOWNLOADED else "disabled")
        show_progress = state.status in (mm.DOWNLOADING, mm.PAUSED, mm.ERROR) and state.total_bytes > 0

        if state.status == mm.DOWNLOADED:
            status.configure(text="In use ✓" if in_use else "Downloaded ✓", text_color=OK)
            primary.configure(text="Use", fg_color=BLUE, state="disabled" if self._selected.get() == model_id else "normal",
                              command=lambda: self._selected.set(model_id) or self.refresh())
            secondary.configure(text="Delete", state="disabled" if in_use else "normal",
                                command=lambda: self._manager.delete(model_id))
        elif state.status == mm.DOWNLOADING:
            status.configure(text=f"{state.fraction:.0%} · {_mb(state.downloaded_bytes)} / {_mb(state.total_bytes)}",
                             text_color=MUTED)
            primary.configure(text="Cancel", fg_color=GREY, state="normal",
                              command=lambda: self._manager.cancel(model_id))
            secondary.configure(text="Delete", state="disabled")
        elif state.status in (mm.PAUSED, mm.ERROR):
            text = f"Paused at {state.fraction:.0%}" if state.status == mm.PAUSED else f"Failed: {state.error[:48]}"
            status.configure(text=text, text_color=WARN if state.status == mm.PAUSED else ERR)
            primary.configure(text="Resume", fg_color=BLUE, state="normal",
                              command=lambda: self._manager.start_download(model_id))
            secondary.configure(text="Delete", state="normal", command=lambda: self._manager.delete(model_id))
        else:
            status.configure(text="Not downloaded", text_color=MUTED)
            primary.configure(text="Download", fg_color=BLUE, state="normal",
                              command=lambda: self._manager.start_download(model_id))
            secondary.configure(text="Delete", state="disabled")

        if show_progress:
            progress.set(state.fraction)
            progress.grid(row=2, column=0, columnspan=4, sticky="we", padx=38, pady=(0, 8))
        else:
            progress.grid_remove()


class GpuRuntimeView(ctk.CTkFrame):
    """Status + download controls for the on-demand CUDA libraries."""

    def __init__(self, master: ctk.CTkBaseClass, host: UiHost, pack: GpuRuntimePack) -> None:
        super().__init__(master)
        self._host = host
        self._pack = pack
        self.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(self, text="GPU runtime (NVIDIA CUDA libraries)", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, sticky="w", padx=10, pady=(8, 0))
        self._status = ctk.CTkLabel(self, text="", text_color=MUTED)
        self._status.grid(row=0, column=1, sticky="e", padx=6, pady=(8, 0))
        self._primary = ctk.CTkButton(self, text="", width=92)
        self._primary.grid(row=0, column=2, padx=(0, 6), pady=(8, 0))
        self._secondary = ctk.CTkButton(self, text="Remove", width=72, fg_color=GREY)
        self._secondary.grid(row=0, column=3, padx=(0, 10), pady=(8, 0))
        ctk.CTkLabel(
            self, text="Needed only to run local models on the GPU (~1.2 GB download, ~1.8 GB on disk).",
            text_color=MUTED, anchor="w",
        ).grid(row=1, column=0, columnspan=4, sticky="w", padx=10, pady=(0, 6))
        self._progress = ctk.CTkProgressBar(self, height=6)
        self._listener = lambda state: self._host.post(lambda: self._show(state))
        pack.add_listener(self._listener)
        self.bind("<Destroy>", lambda e: e.widget is self and pack.remove_listener(self._listener))
        self._show(pack.state())

    def _show(self, state: PackState) -> None:
        if not self.winfo_exists():
            return
        if state.status == rp.INSTALLED:
            source = "bundled with Python packages" if state.source == "pip" else "installed"
            self._status.configure(text=f"Ready ✓ ({source})", text_color=OK)
            self._primary.configure(text="Download", state="disabled", fg_color=GREY)
            self._secondary.configure(state="normal" if state.source == "pack" else "disabled",
                                      command=self._pack.remove)
        elif state.status in (rp.DOWNLOADING, rp.EXTRACTING):
            label = "Installing…" if state.status == rp.EXTRACTING else (
                f"{state.fraction:.0%} · {_mb(state.downloaded_bytes)} / {_mb(state.total_bytes)}")
            self._status.configure(text=label, text_color=MUTED)
            self._primary.configure(text="Cancel", fg_color=GREY, command=self._pack.cancel,
                                    state="disabled" if state.status == rp.EXTRACTING else "normal")
            self._secondary.configure(state="disabled")
        elif state.status in (rp.PAUSED, rp.ERROR):
            text = f"Paused at {state.fraction:.0%}" if state.status == rp.PAUSED else f"Failed: {state.error[:48]}"
            self._status.configure(text=text, text_color=WARN if state.status == rp.PAUSED else ERR)
            self._primary.configure(text="Resume", fg_color=BLUE, state="normal", command=self._pack.start_install)
            self._secondary.configure(state="normal", command=self._pack.remove)
        else:
            self._status.configure(text="Not installed (CPU only)", text_color=WARN)
            self._primary.configure(text="Download", fg_color=BLUE, state="normal", command=self._pack.start_install)
            self._secondary.configure(state="disabled")

        if state.status in (rp.DOWNLOADING, rp.PAUSED, rp.ERROR) and state.total_bytes:
            self._progress.set(state.fraction)
            self._progress.grid(row=2, column=0, columnspan=4, sticky="we", padx=10, pady=(0, 8))
        else:
            self._progress.grid_remove()
