from __future__ import annotations

import pygame
from collections import deque
from .config import SimulationConfig, config_signature
from .sim import Simulation


class Renderer:
    BG_TOP = (127, 178, 255)
    BG_BOTTOM = (186, 220, 255)
    HIGHLIGHT = (255, 245, 180)
    PANEL = (28, 44, 34)
    TEXT = (232, 238, 220)
    LAND_BASE = (95, 140, 80)
    SHALLOW_BASE = (86, 156, 176)
    DEEP_BASE = (52, 104, 156)

    def __init__(self, cfg: SimulationConfig):
        pygame.init()
        self.cfg = cfg
        self.world_view_width = 1200
        self.world_view_height = 900
        self.panel_width = 400
        self.world_size = (cfg.world.width, cfg.world.height)
        self.size = (self.world_view_width + self.panel_width, self.world_view_height)
        self.surface = pygame.display.set_mode(self.size)
        pygame.display.set_caption("生态系统沙盒 V2")
        self.font = self._create_font(16)
        self.small = self._create_font(13)
        self.tiny = self._create_font(11)
        self._gen_font_cache: dict[int, pygame.font.Font] = {}
        self.selected_id: int | None = None
        self.series_animals = deque(maxlen=160)
        self.series_plants = deque(maxlen=160)
        self.series_species = deque(maxlen=160)

        self.console_open = False
        self.console_input = ""
        self.console_log = deque(maxlen=10)

        self.button_rects: dict[str, pygame.Rect] = {}

    def _create_font(self, size: int) -> pygame.font.Font:
        candidates = [
            "microsoftyahei",
            "microsoft yahei",
            "simhei",
            "simsun",
            "pingfangsc",
            "noto sans cjk sc",
            "wenquanyizenheifont",
            "arialunicodems",
            "consolas",
        ]
        for name in candidates:
            path = pygame.font.match_font(name)
            if path:
                return pygame.font.Font(path, size)
        return pygame.font.SysFont(None, size)

    def _draw_text(self, text: str, x: int, y: int, color=TEXT, small: bool = False):
        font = self.small if small else self.font
        s = font.render(text, True, color)
        self.surface.blit(s, (x, y))

    def _draw_generation_label(
        self,
        x: int,
        y: int,
        generation: int,
        color=(0, 0, 0),
        x_offset: int = 0,
        y_offset: int = 0,
        cube_size: int = 8,
    ) -> None:
        label = str(generation + 1)
        # Auto-fit font size to the voxel front face so wheel zoom changes text size in real time.
        max_w = max(8, int(cube_size * 0.9))
        max_h = max(8, int(cube_size * 0.75))
        font_size = min(48, max(8, int(cube_size * 0.9)))
        font = self._gen_font_cache.get(font_size)
        if font is None:
            font = self._create_font(font_size)
            self._gen_font_cache[font_size] = font
        tw, th = font.size(label)
        while font_size > 8 and (tw > max_w or th > max_h):
            font_size -= 1
            font = self._gen_font_cache.get(font_size)
            if font is None:
                font = self._create_font(font_size)
                self._gen_font_cache[font_size] = font
            tw, th = font.size(label)
        s = font.render(label, True, color)
        rect = s.get_rect(center=(x + x_offset, y + y_offset))
        self.surface.blit(s, rect.topleft)

    def world_to_screen(self, sim: Simulation, x: float, y: float) -> tuple[int, int]:
        z = sim.control.camera_zoom
        dx = (x - sim.control.camera_x) % sim.world_w
        dy = (y - sim.control.camera_y) % sim.world_h
        sx = int(dx * z)
        sy = int(dy * z)
        return sx, sy

    def screen_to_world(self, sim: Simulation, sx: int, sy: int) -> tuple[float, float]:
        z = max(1e-6, sim.control.camera_zoom)
        x = (sx / z) + sim.control.camera_x
        y = (sy / z) + sim.control.camera_y
        return x % sim.world_w, y % sim.world_h

    def _screen_positions(self, sim: Simulation, x: float, y: float) -> list[tuple[int, int]]:
        z = sim.control.camera_zoom
        sx, sy = self.world_to_screen(sim, x, y)
        positions: list[tuple[int, int]] = []
        view_w = self.world_view_width
        view_h = self.world_view_height
        world_w_px = int(sim.world_w * z)
        world_h_px = int(sim.world_h * z)
        if world_w_px <= 0 or world_h_px <= 0:
            return [(sx, sy)]

        tx_min = int((-sx) // world_w_px) - 1
        tx_max = int((view_w - sx) // world_w_px) + 1
        ty_min = int((-sy) // world_h_px) - 1
        ty_max = int((view_h - sy) // world_h_px) + 1

        for tx in range(tx_min, tx_max + 1):
            for ty in range(ty_min, ty_max + 1):
                px = sx + tx * world_w_px
                py = sy + ty * world_h_px
                if -24 <= px <= view_w + 24 and -24 <= py <= view_h + 24:
                    positions.append((px, py))

        if not positions:
            positions.append((sx, sy))
        return positions

    def _draw_button(self, x: int, y: int, w: int, h: int, text: str, key: str, mouse_pos: tuple[int, int]) -> None:
        rect = pygame.Rect(x, y, w, h)
        self.button_rects[key] = rect
        hover = rect.collidepoint(mouse_pos)
        fill = (78, 106, 84) if hover else (58, 80, 63)
        border = (150, 190, 150) if hover else (92, 130, 95)
        pygame.draw.rect(self.surface, fill, rect, border_radius=6)
        pygame.draw.rect(self.surface, border, rect, 1, border_radius=6)
        s = self.small.render(text, True, self.TEXT)
        sr = s.get_rect(center=rect.center)
        self.surface.blit(s, sr.topleft)

    def _shade(self, color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
        return (
            max(0, min(255, int(color[0] * factor))),
            max(0, min(255, int(color[1] * factor))),
            max(0, min(255, int(color[2] * factor))),
        )

    def _draw_voxel(self, sx: int, sy: int, size: int, color: tuple[int, int, int], selected: bool = False) -> None:
        # Fake-isometric voxel: top + right + front faces for a Minecraft-like pixel feel.
        h = max(3, size // 2)
        top = [
            (sx, sy - h),
            (sx + size, sy - h // 2),
            (sx, sy),
            (sx - size, sy - h // 2),
        ]
        right = [
            (sx + size, sy - h // 2),
            (sx + size, sy + h),
            (sx, sy + h + h // 2),
            (sx, sy),
        ]
        front = [
            (sx - size, sy - h // 2),
            (sx, sy),
            (sx, sy + h + h // 2),
            (sx - size, sy + h),
        ]

        top_c = self._shade(color, 1.15)
        right_c = self._shade(color, 0.9)
        front_c = self._shade(color, 0.72)

        pygame.draw.polygon(self.surface, front_c, front)
        pygame.draw.polygon(self.surface, right_c, right)
        pygame.draw.polygon(self.surface, top_c, top)
        edge = (25, 25, 25) if not selected else (255, 245, 180)
        pygame.draw.polygon(self.surface, edge, top, 1)
        pygame.draw.polygon(self.surface, edge, right, 1)
        pygame.draw.polygon(self.surface, edge, front, 1)

    def _draw_block_ground(self, sim: Simulation, world_w: int, world_h: int) -> None:
        zoom = sim.control.camera_zoom
        cam_x = sim.control.camera_x
        cam_y = sim.control.camera_y
        tile_world = max(8.0, float(getattr(sim, "land_tile_size", 32.0)))
        tile_px = max(4, int(tile_world * zoom))
        start_x = -int((cam_x % tile_world) * zoom)
        start_y = -int((cam_y % tile_world) * zoom)
        cols = int(getattr(sim, "land_cols", max(1, sim.world_w // tile_world)))
        rows = int(getattr(sim, "land_rows", max(1, sim.world_h // tile_world)))

        gy = 0
        for sy in range(start_y - tile_px, world_h + tile_px, tile_px):
            gx = 0
            for sx in range(start_x - tile_px, world_w + tile_px, tile_px):
                world_x = cam_x + (sx / max(1e-6, zoom))
                world_y = cam_y + (sy / max(1e-6, zoom))
                tx = int(world_x // tile_world) % cols
                ty = int(world_y // tile_world) % rows

                wt = sim.water_type_grid[ty][tx] if hasattr(sim, "water_type_grid") else 0
                fert = sim.fertility_grid[ty][tx] if hasattr(sim, "fertility_grid") else 50.0
                fert_t = max(0.0, min(1.0, fert / 100.0))
                if wt == 0:
                    base = self.LAND_BASE
                elif wt == 1:
                    base = self.SHALLOW_BASE
                else:
                    base = self.DEEP_BASE

                # Fertility drives brightness; slight checker keeps pixel block texture readable.
                checker = 1.03 if (gx + gy) % 2 == 0 else 0.97
                shade = (0.72 + 0.45 * fert_t) * checker
                c = self._shade(base, shade)
                pygame.draw.rect(self.surface, c, (sx, sy, tile_px + 1, tile_px + 1))
                gx += 1
            gy += 1

    def draw(self, sim: Simulation) -> None:
        self.button_rects.clear()
        mouse_pos = pygame.mouse.get_pos()
        world_w = self.world_view_width
        world_h = self.world_view_height

        for y in range(world_h):
            t = y / max(1, world_h - 1)
            r = int(self.BG_TOP[0] * (1 - t) + self.BG_BOTTOM[0] * t)
            g = int(self.BG_TOP[1] * (1 - t) + self.BG_BOTTOM[1] * t)
            b = int(self.BG_TOP[2] * (1 - t) + self.BG_BOTTOM[2] * t)
            pygame.draw.line(self.surface, (r, g, b), (0, y), (world_w, y))
        self._draw_block_ground(sim, world_w, world_h)

        for p in sim.plants:
            if getattr(p, "dormancy_left", 0.0) > 0:
                continue
            for sx, sy in self._screen_positions(sim, p.x, p.y):
                if 0 <= sx < world_w and 0 <= sy < world_h:
                    r = max(1, int(p.radius * sim.control.camera_zoom))
                    color = tuple(p.color)
                    if p.hurt_flash_timer > 0 and int(p.hurt_flash_timer * 24) % 2 == 0:
                        color = (255, 255, 255)
                    self._draw_voxel(sx, sy, max(3, r), color)
                    if r >= 8:
                        self._draw_generation_label(
                            sx,
                            sy,
                            p.generation,
                            color=(0, 0, 0),
                            x_offset=-(max(3, r) // 2),
                            y_offset=max(2, max(3, r) // 3),
                            cube_size=max(3, r),
                        )

        for a in sim.animals:
            for sx, sy in self._screen_positions(sim, a.x, a.y):
                if 0 <= sx < world_w and 0 <= sy < world_h:
                    color = tuple(a.color)
                    if a.hurt_flash_timer > 0 and int(a.hurt_flash_timer * 24) % 2 == 0:
                        color = (255, 255, 255)
                    if self.selected_id == a.id:
                        color = self.HIGHLIGHT
                    r = max(2, int(a.radius * sim.control.camera_zoom))
                    self._draw_voxel(sx, sy, max(4, r), color, selected=(self.selected_id == a.id))
                    if r >= 9:
                        self._draw_generation_label(
                            sx,
                            sy,
                            a.generation,
                            color=(0, 0, 0),
                            x_offset=-(max(4, r) // 2),
                            y_offset=max(2, max(4, r) // 3),
                            cube_size=max(4, r),
                        )

        pygame.draw.line(self.surface, (60, 68, 76), (world_w, 0), (world_w, world_h), 2)
        pygame.draw.rect(self.surface, self.PANEL, (world_w + 2, 0, 398, world_h))

        latest = sim.telemetry.latest()
        if latest:
            self.series_animals.append(latest.animals)
            self.series_plants.append(latest.plants)
            self.series_species.append(latest.species_count)

        self._draw_text("生态系统调试面板 V2", world_w + 16, 16)
        self._draw_text(config_signature(sim.cfg), world_w + 16, 40, small=True)
        self._draw_text(f"步数: {sim.step_count}", world_w + 16, 68)
        self._draw_text(f"时间: {sim.sim_time:8.1f}s", world_w + 16, 90)
        self._draw_text(f"植物: {len(sim.plants)} / {sim.cfg.world.max_plants}", world_w + 16, 116)
        self._draw_text(f"动物: {len(sim.animals)} / {sim.cfg.world.max_animals}", world_w + 16, 138)
        self._draw_text(f"时间倍率: {sim.control.time_scale:.2f}", world_w + 16, 164)
        self._draw_text(f"光照: {sim.control.light_intensity:.2f}", world_w + 16, 186)
        self._draw_text(f"暂停: {'是' if sim.control.paused else '否'}", world_w + 16, 208)

        if latest:
            self._draw_text(f"平均动物能量: {latest.avg_animal_energy:7.2f}", world_w + 16, 234)
            self._draw_text(f"出生: {latest.births}", world_w + 16, 256)
            self._draw_text(f"饥饿死亡: {latest.deaths_starve}", world_w + 16, 278)
            self._draw_text(f"年龄死亡: {latest.deaths_age}", world_w + 16, 300)
            self._draw_text(f"物种数: {latest.species_count}", world_w + 16, 322)

        max_animal_gen = max((a.generation for a in sim.animals), default=0) + (1 if sim.animals else 0)
        max_plant_gen = max((p.generation for p in sim.plants), default=0) + (1 if sim.plants else 0)
        self._draw_text(f"动物最高代数: {max_animal_gen}", world_w + 16, 346)
        self._draw_text(f"植物最高代数: {max_plant_gen}", world_w + 16, 368)

        self._draw_text("快捷键: 空格暂停 +/-倍速 []光照", world_w + 16, 394, small=True)
        self._draw_text("WASD移动相机 QE缩放", world_w + 16, 414, small=True)
        self._draw_text("长按: P/O/T  (存档用右侧按钮)", world_w + 16, 434, small=True)

        self._draw_button(world_w + 16, 470, 112, 34, "载入生物", "load_genome", mouse_pos)
        self._draw_button(world_w + 136, 470, 112, 34, "保存存档", "save_world", mouse_pos)
        self._draw_button(world_w + 256, 470, 112, 34, "读取存档", "load_world", mouse_pos)
        self._draw_button(world_w + 16, 508, 352, 30, "保存选中生物", "save_selected", mouse_pos)
        self._draw_button(world_w + 16, 542, 352, 30, "世界设置", "world_settings", mouse_pos)

        self._draw_series(world_w + 16, 580, 360, 108)
        self._draw_text("动物 / 植物 / 物种", world_w + 16, 690, small=True)

        self._draw_selected_panel(sim, world_w + 16, 712)
        self._draw_console(world_w)

        pygame.display.flip()

    def _draw_series(self, x: int, y: int, w: int, h: int) -> None:
        pygame.draw.rect(self.surface, (34, 41, 48), (x, y, w, h), border_radius=6)
        if len(self.series_animals) < 2:
            return
        mx = max(max(self.series_animals), max(self.series_plants), max(self.series_species), 1)

        def poly(series, color):
            pts = []
            n = len(series)
            for i, v in enumerate(series):
                px = x + int(i * (w - 1) / max(1, n - 1))
                py = y + h - int((v / mx) * (h - 4)) - 2
                pts.append((px, py))
            if len(pts) > 1:
                pygame.draw.lines(self.surface, color, False, pts, 2)

        poly(self.series_animals, (250, 100, 90))
        poly(self.series_plants, (90, 220, 120))
        poly(self.series_species, (120, 170, 255))

    def _draw_selected_panel(self, sim: Simulation, x: int, y: int) -> None:
        target = None
        for a in sim.animals:
            if a.id == self.selected_id:
                target = a
                break
        if target is None:
            for p in sim.plants:
                if p.id == self.selected_id:
                    target = p
                    break

        if target is None:
            self._draw_text("点击生物查看属性", x, y)
            return

        self._draw_text(f"ID: {target.id} 类型: {target.type}", x, y)
        self._draw_text(f"坐标: ({target.x:.1f}, {target.y:.1f})", x, y + 24, small=True)
        self._draw_text(f"能量: {target.energy:.2f}/{target.max_energy:.2f}", x, y + 44, small=True)
        self._draw_text(f"半径: {target.radius:.2f} 质量: {target.mass:.2f}", x, y + 64, small=True)
        self._draw_text(f"年龄: {target.age:.2f}/{target.lifespan:.2f}", x, y + 84, small=True)
        if target.type == "animal":
            self._draw_text(f"速度: {target.speed:.2f} 代际: {target.generation}", x, y + 104, small=True)
        else:
            self._draw_text(f"代际: {target.generation}", x, y + 104, small=True)

    def _draw_console(self, world_w: int) -> None:
        if not self.console_open:
            return
        x, y, w, h = 12, self.world_view_height - 210, world_w - 24, 198
        pygame.draw.rect(self.surface, (10, 14, 20), (x, y, w, h), border_radius=8)
        pygame.draw.rect(self.surface, (60, 70, 85), (x, y, w, h), 1, border_radius=8)
        self._draw_text("控制台 (回车执行)", x + 10, y + 8, small=True)
        self._draw_text("> " + self.console_input, x + 10, y + 34)
        yy = y + 62
        for line in self.console_log:
            self._draw_text(line, x + 10, yy, small=True)
            yy += 18

    def handle_click(self, sim: Simulation, mx: int, my: int) -> str | None:
        if mx > self.world_view_width:
            for key, rect in self.button_rects.items():
                if rect.collidepoint(mx, my):
                    return key
            return None

        wx, wy = self.screen_to_world(sim, mx, my)
        best = None
        best_d2 = 1e18
        for e in [*sim.animals, *sim.plants]:
            if getattr(e, "type", "") == "plant" and getattr(e, "dormancy_left", 0.0) > 0:
                continue
            d2 = sim._dist2_torus(wx, wy, e.x, e.y)
            rr = (e.radius + 4.0) ** 2
            if d2 <= rr and d2 < best_d2:
                best = e
                best_d2 = d2
        self.selected_id = best.id if best else None
        return None

    def append_console_log(self, msg: str) -> None:
        self.console_log.appendleft(msg)
