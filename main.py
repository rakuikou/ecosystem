from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys
import tkinter as tk
from tkinter import filedialog
import pygame

from ecosim.config import load_config
from ecosim.render import Renderer
from ecosim.sim import Simulation


def _pick_file_save(title: str, suffix: str = ".json") -> Path | None:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.asksaveasfilename(
        title=title,
        defaultextension=suffix,
        filetypes=[("JSON", "*.json"), ("All files", "*.*")],
    )
    root.destroy()
    return Path(selected) if selected else None


def _pick_file_open(title: str) -> Path | None:
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title=title,
        filetypes=[("JSON", "*.json"), ("All files", "*.*")],
    )
    root.destroy()
    return Path(selected) if selected else None


def _run_console_command(sim: Simulation, renderer: Renderer, cmd: str) -> None:
    s = cmd.strip()
    if not s:
        return
    parts = s.split()
    name = parts[0].lower()

    try:
        if name == "pause":
            sim.control.paused = True
            renderer.append_console_log("已暂停")
        elif name == "resume":
            sim.control.paused = False
            renderer.append_console_log("已继续")
        elif name == "speed" and len(parts) >= 2:
            sim.set_time_scale(float(parts[1]))
            renderer.append_console_log(f"时间倍率={sim.control.time_scale:.2f}")
        elif name == "light" and len(parts) >= 2:
            sim.set_light(float(parts[1]))
            renderer.append_console_log(f"光照={sim.control.light_intensity:.2f}")
        elif name == "save" and len(parts) >= 2:
            p = Path(parts[1])
            sim.save_world(p)
            renderer.append_console_log(f"已保存: {p}")
        elif name == "load" and len(parts) >= 2:
            p = Path(parts[1])
            sim.load_world(p)
            renderer.append_console_log(f"已读取: {p}")
        elif name == "add" and len(parts) >= 2:
            t = parts[1].lower()
            if t == "plant":
                sim.add_plant()
                renderer.append_console_log("已添加植物")
            elif t == "animal":
                sim.add_animal()
                renderer.append_console_log("已添加动物")
            else:
                renderer.append_console_log("add 仅支持 plant/animal")
        elif name == "load_genome" and len(parts) >= 2:
            p = Path(parts[1])
            spec = json.loads(p.read_text(encoding="utf-8-sig"))
            count_override = int(parts[2]) if len(parts) >= 3 else None
            created = sim.spawn_from_genome_spec(spec, count_override)
            renderer.append_console_log(f"已载入基因组并生成 {created} 个生物")
        elif name == "export":
            out = Path("telemetry_export.csv")
            sim.telemetry.export_csv(out)
            renderer.append_console_log(f"统计已导出: {out}")
        else:
            renderer.append_console_log("命令无效")
    except Exception as ex:
        renderer.append_console_log(f"命令失败: {ex}")


def run(config_path: str) -> None:
    cfg_path = Path(config_path)
    if not cfg_path.exists() and getattr(sys, "frozen", False):
        base = Path(getattr(sys, "_MEIPASS", Path.cwd()))
        bundled = base / "config.yaml"
        if bundled.exists():
            cfg_path = bundled
    cfg = load_config(cfg_path)
    sim = Simulation(cfg)
    renderer = Renderer(cfg)

    clock = pygame.time.Clock()
    fixed_dt = 1.0 / cfg.world.logic_hz
    lag = 0.0
    running = True

    cam_speed = 300.0
    dragging = False
    drag_moved = False
    drag_last = (0, 0)

    hold_accum = {
        "add_animal": 0.0,
        "add_plant": 0.0,
        "zoom_in": 0.0,
        "zoom_out": 0.0,
        "speed_up": 0.0,
        "speed_down": 0.0,
        "light_up": 0.0,
        "light_down": 0.0,
        "export": 0.0,
    }
    hold_interval = {
        "add_animal": 0.08,
        "add_plant": 0.08,
        "zoom_in": 0.06,
        "zoom_out": 0.06,
        "speed_up": 0.18,
        "speed_down": 0.18,
        "light_up": 0.15,
        "light_down": 0.15,
        "export": 0.5,
    }

    def wrap_camera() -> None:
        sim.control.camera_x %= sim.world_w
        sim.control.camera_y %= sim.world_h

    def zoom_keep_center(new_zoom: float) -> None:
        old_zoom = max(1e-6, sim.control.camera_zoom)
        new_zoom = max(0.2, min(8.0, new_zoom))
        center_x = sim.control.camera_x + (renderer.world_view_width / old_zoom) * 0.5
        center_y = sim.control.camera_y + (renderer.world_view_height / old_zoom) * 0.5
        sim.control.camera_zoom = new_zoom
        sim.control.camera_x = center_x - (renderer.world_view_width / new_zoom) * 0.5
        sim.control.camera_y = center_y - (renderer.world_view_height / new_zoom) * 0.5
        wrap_camera()

    def do_save_dialog() -> None:
        p = _pick_file_save("保存存档")
        if p:
            sim.save_world(p)
            renderer.append_console_log(f"已保存: {p}")

    def do_load_dialog() -> None:
        p = _pick_file_open("读取存档")
        if p:
            sim.load_world(p)
            renderer.append_console_log(f"已读取: {p}")

    def do_load_genome_dialog() -> None:
        p = _pick_file_open("载入生物基因组")
        if p:
            spec = json.loads(p.read_text(encoding="utf-8-sig"))
            created = sim.spawn_from_genome_spec(spec, None)
            renderer.append_console_log(f"已载入基因组并生成 {created} 个生物")

    def do_save_selected_dialog() -> None:
        sid = renderer.selected_id
        if sid is None:
            renderer.append_console_log("未选中生物，无法保存")
            return
        target = None
        for a in sim.animals:
            if a.id == sid:
                target = a
                kind = "animal"
                break
        if target is None:
            for p in sim.plants:
                if p.id == sid:
                    target = p
                    kind = "plant"
                    break
        if target is None:
            renderer.append_console_log("选中生物不存在")
            return

        out = {
            "kind": kind,
            "count": 1,
            "energy": target.energy,
            "color": target.color,
            "genes": target.genes,
        }
        if kind == "animal":
            out["brain_weights"] = target.brain_weights
        p = _pick_file_save("保存选中生物基因组")
        if p:
            p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            renderer.append_console_log(f"已保存选中生物: {p}")

    while running:
        frame_dt = clock.tick(cfg.world.target_fps) / 1000.0
        lag += frame_dt

        keys = pygame.key.get_pressed()
        if not renderer.console_open:
            if keys[pygame.K_w] or keys[pygame.K_UP]:
                sim.control.camera_y -= cam_speed * frame_dt / max(1e-6, sim.control.camera_zoom)
            if keys[pygame.K_s] or keys[pygame.K_DOWN]:
                sim.control.camera_y += cam_speed * frame_dt / max(1e-6, sim.control.camera_zoom)
            if keys[pygame.K_a] or keys[pygame.K_LEFT]:
                sim.control.camera_x -= cam_speed * frame_dt / max(1e-6, sim.control.camera_zoom)
            if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
                sim.control.camera_x += cam_speed * frame_dt / max(1e-6, sim.control.camera_zoom)

            active_map = {
                "add_animal": keys[pygame.K_o],
                "add_plant": keys[pygame.K_p],
                "zoom_in": keys[pygame.K_e],
                "zoom_out": keys[pygame.K_q],
                "speed_up": keys[pygame.K_EQUALS] or keys[pygame.K_PLUS],
                "speed_down": keys[pygame.K_MINUS],
                "light_up": keys[pygame.K_RIGHTBRACKET],
                "light_down": keys[pygame.K_LEFTBRACKET],
                "export": keys[pygame.K_t],
            }

            for k, active in active_map.items():
                if active:
                    hold_accum[k] += frame_dt
                    while hold_accum[k] >= hold_interval[k]:
                        hold_accum[k] -= hold_interval[k]
                        if k == "add_animal":
                            sim.add_animal()
                        elif k == "add_plant":
                            sim.add_plant()
                        elif k == "zoom_in":
                            zoom_keep_center(sim.control.camera_zoom * 1.05)
                        elif k == "zoom_out":
                            zoom_keep_center(sim.control.camera_zoom / 1.05)
                        elif k == "speed_up":
                            sim.set_time_scale(sim.control.time_scale * 1.1)
                        elif k == "speed_down":
                            sim.set_time_scale(sim.control.time_scale / 1.1)
                        elif k == "light_up":
                            sim.set_light(sim.control.light_intensity * 1.05)
                        elif k == "light_down":
                            sim.set_light(sim.control.light_intensity * 0.95)
                        elif k == "export":
                            out = Path("telemetry_export.csv")
                            sim.telemetry.export_csv(out)
                            renderer.append_console_log(f"统计已导出: {out}")
                else:
                    hold_accum[k] = 0.0

        wrap_camera()

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.MOUSEBUTTONDOWN:
                if e.button == 1:
                    if e.pos[0] <= renderer.world_view_width:
                        dragging = True
                        drag_moved = False
                        drag_last = e.pos
                    else:
                        action = renderer.handle_click(sim, *e.pos)
                        if action == "save_world":
                            do_save_dialog()
                        elif action == "load_world":
                            do_load_dialog()
                        elif action == "load_genome":
                            do_load_genome_dialog()
                        elif action == "save_selected":
                            do_save_selected_dialog()
                elif e.button == 4:
                    zoom_keep_center(sim.control.camera_zoom * 1.08)
                elif e.button == 5:
                    zoom_keep_center(sim.control.camera_zoom / 1.08)
            elif e.type == pygame.MOUSEMOTION:
                if dragging:
                    dx = e.pos[0] - drag_last[0]
                    dy = e.pos[1] - drag_last[1]
                    if abs(dx) + abs(dy) > 1:
                        drag_moved = True
                    sim.control.camera_x -= dx / max(1e-6, sim.control.camera_zoom)
                    sim.control.camera_y -= dy / max(1e-6, sim.control.camera_zoom)
                    wrap_camera()
                    drag_last = e.pos
            elif e.type == pygame.MOUSEBUTTONUP:
                if e.button == 1 and dragging:
                    dragging = False
                    if not drag_moved:
                        action = renderer.handle_click(sim, *e.pos)
                        if action == "save_world":
                            do_save_dialog()
                        elif action == "load_world":
                            do_load_dialog()
                        elif action == "load_genome":
                            do_load_genome_dialog()
                        elif action == "save_selected":
                            do_save_selected_dialog()
            elif e.type == pygame.KEYDOWN:
                if renderer.console_open:
                    if e.key == pygame.K_RETURN:
                        _run_console_command(sim, renderer, renderer.console_input)
                        renderer.console_input = ""
                    elif e.key == pygame.K_BACKSPACE:
                        renderer.console_input = renderer.console_input[:-1]
                    elif e.key == pygame.K_ESCAPE:
                        renderer.console_open = False
                    else:
                        if e.unicode and e.unicode.isprintable():
                            renderer.console_input += e.unicode
                    continue

                if e.key == pygame.K_c:
                    renderer.console_open = not renderer.console_open
                elif e.key == pygame.K_SPACE:
                    sim.control.paused = not sim.control.paused

        max_logic_steps = 5
        steps = 0
        while lag >= fixed_dt and steps < max_logic_steps:
            sim.step(fixed_dt)
            lag -= fixed_dt
            steps += 1
        if steps == max_logic_steps:
            lag = 0.0

        renderer.draw(sim)

    pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="二维生态系统沙盒")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
