from pathlib import Path

import fitz
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

from pdfrw import PdfReader, PageMerge, PdfWriter

from plotting.utils import strip_axis


def compute_bbox_union(bboxes):
    x0 = min(b.x0 for b in bboxes)
    y0 = min(b.y0 for b in bboxes)
    x1 = max(b.x1 for b in bboxes)
    y1 = max(b.y1 for b in bboxes)
    return Bbox.from_extents(x0, y0, x1, y1)


class FigureManager:
    def __init__(self, fig, axes, axis_labels, layout_structure=None):
        self.fig = fig
        self.axes = axes
        self.axis_labels = axis_labels
        self.layout_structure = layout_structure

    def insert_pdf_into_axis(self, ax, pdf_path, base_pdf_path, output_path, offset=None, scale=None):
        from pdfrw import PdfReader, PdfWriter, PageMerge

        axis_bboxes, _ = self.compute_group_bboxes()
        bbox = axis_bboxes.get(ax)
        if bbox is None:
            raise ValueError("Axis not found in layout structure.")

        fig = self.fig
        fig_width, fig_height = fig.get_size_inches()

        left = bbox.x0 * fig_width * 72
        bottom = bbox.y0 * fig_height * 72
        width = bbox.width * fig_width * 72
        height = bbox.height * fig_height * 72

        base_pdf = PdfReader(base_pdf_path)
        overlay_pdf = PdfReader(pdf_path)
        base_page = base_pdf.pages[0]
        overlay_page = overlay_pdf.pages[0]

        overlay_merge = PageMerge()
        overlay_merge.add(overlay_page)
        overlay = overlay_merge[0]

        if overlay is None:
            raise RuntimeError("Failed to load overlay page.")

        original_width, original_height = overlay.w, overlay.h
        # If no manual scale is passed, fit to box
        box_scale = min(width / original_width, height / original_height)
        if scale is None:
            scale = box_scale
        else:
            scale *= box_scale

        scaled_width = original_width * scale
        scaled_height = original_height * scale

        # Always center the overlay inside the bbox
        x_center_offset = (width - scaled_width) / 2
        y_center_offset = (height - scaled_height) / 2

        left += x_center_offset
        bottom += y_center_offset

        overlay.scale(scale)

        # Diagnostic: aspect ratios
        target_aspect = width / height
        pdf_aspect = original_width / original_height
        aspect_diff = target_aspect / pdf_aspect

        if aspect_diff > 1:
            print(f"⚠️  PDF is too short by ~{(aspect_diff - 1) * 100:.1f}% to perfectly fit the axis box.")
        elif aspect_diff < 1:
            print(f"⚠️  PDF is too narrow by ~{(1 - aspect_diff) * 100:.1f}% to perfectly fit the axis box.")
        else:
            print(f"✅ Aspect ratio matches perfectly.")

        if offset is not None:
            x_frac, y_frac = offset
            x_offset_pts = x_frac * width
            y_offset_pts = y_frac * height

            left += x_offset_pts
            bottom += y_offset_pts

        overlay.x = left
        overlay.y = bottom

        PageMerge(base_page).add(overlay).render()
        PdfWriter(output_path, trailer=base_pdf).write()
        print(f"✅ {output_path} created with {pdf_path} embedded at axis location.")

    def finalise_figure(self,
                        filename,
                        w_pad=0.05,
                        h_pad=0.05,
                        wspace=0.1,
                        hspace=0.1,
                        left_margin=0.02,
                        right_margin=0.00,
                        top_margin=0.03,
                        bottom_margin=0.00,
                        show=True,
                        fig_draw_callbacks=None,
                        draw_debug_boxes=False,
                        pdf_axes=None):
        """
        Apply constrained layout padding, save the figure, and optionally show it.

        Parameters:
        - fig: matplotlib.figure.Figure (required)
        - filename: str, path to save the figure (default: "figure.pdf")
        - w_pad, h_pad, wspace, hspace: float, padding options for constrained layout
        - show: bool, whether to call plt.show() after saving (default: True)
        """
        # fig.set_constrained_layout_pads(
        #     w_pad=w_pad,
        #     h_pad=h_pad,
        #     wspace=wspace,
        #     hspace=hspace
        # )
        rect = (
            left_margin,
            bottom_margin,
            1 - left_margin - right_margin,
            1 - top_margin - bottom_margin
        )
        # self.fig.get_layout_engine().set(hspace=hspace, wspace=wspace, h_pad=h_pad, w_pad=w_pad, rect=rect)
        # self.fig.get_layout_engine().set(h_pad=h_pad, w_pad=w_pad, rect=rect)

        # fig.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
        # self.fig.tight_layout()

        self.fig.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.03)

        if pdf_axes:
            for pdf_ax in pdf_axes:
                ax = pdf_ax['ax']
                strip_axis(ax)

        self.fig.canvas.draw()
        # self.draw_aligned_grid_boxes()
        self.add_panel_labels()
        if draw_debug_boxes:
            self.draw_group_bboxes()

        if fig_draw_callbacks:
            for fig_draw_callback, callback_args in fig_draw_callbacks:
                fig_draw_callback(self.fig, **callback_args)

        filename = Path("figure_pdfs") / filename
        self.fig.savefig(filename)
        print("Saved figure to {}".format(filename))
        if show:
            self.fig.show()

        if pdf_axes:
            for pdf_ax in pdf_axes:
                ax = pdf_ax['ax']
                pdf_file = pdf_ax['pdf_file']
                percentage_offset = pdf_ax.get('percentage_offset', None)
                scale = pdf_ax.get('scale', None)
                strip_axis(ax)  # Optionally strip axis visuals
                self.insert_pdf_into_axis(ax, pdf_path=pdf_file, base_pdf_path=filename, output_path=filename, offset=percentage_offset, scale=scale)

    def compute_group_bboxes(self):
        self.fig.canvas.draw()
        axis_bboxes = {}
        group_bboxes = {}

        renderer = self.fig.canvas.get_renderer()

        def recurse(name, obj):
            if isinstance(obj, dict):
                children = []
                for subname, subobj in obj.items():
                    child_bbox = recurse(subname, subobj)
                    if child_bbox:
                        children.append(child_bbox)
                if children:
                    group_bbox = compute_bbox_union(children)
                    group_bboxes[name] = group_bbox
                    return group_bbox
            elif isinstance(obj, list):
                bboxes = []
                for ax in obj:
                    bbox = ax.get_tightbbox(renderer).transformed(self.fig.transFigure.inverted())
                    axis_bboxes[ax] = bbox
                    bboxes.append(bbox)
                if bboxes:
                    group_bbox = compute_bbox_union(bboxes)
                    group_bboxes[name] = group_bbox
                    return group_bbox
            return None

        recurse("root", self.layout_structure)
        return axis_bboxes, group_bboxes

    def draw_group_bboxes(self, color="#b3d9ff", alpha=0.15, zorder=-10):
        _, group_bboxes = self.compute_group_bboxes()
        for name, bbox in group_bboxes.items():
            if name == "root":
                continue  # skip root
            rect = Rectangle(
                (bbox.x0, bbox.y0), bbox.width, bbox.height,
                transform=self.fig.transFigure,
                facecolor=color,
                edgecolor='black',
                linestyle='--',
                linewidth=1.0,
                alpha=alpha,
                zorder=zorder
            )
            self.fig.patches.append(rect)

    def add_panel_labels(self, fontsize=32, fontfamily='arial', dx=-0.010, dy=0.03):
        _, group_bboxes = self.compute_group_bboxes()
        for label, bbox in group_bboxes.items():
            if label == "root":
                continue
            x = bbox.x0 + dx
            y = bbox.y1 + dy
            self.fig.text(
                x, y, label,
                fontsize=fontsize,
                verticalalignment='top',
                horizontalalignment='left',
                fontfamily=fontfamily
            )









    # def get_aligned_grid_bounding_boxes(self):
    #     """
    #     Aligns outer bounding boxes across a GridSpec layout,
    #     ensuring all axes in the same row/column share left/right/top/bottom edges.
    #
    #     Returns:
    #         Dict[ax] -> aligned Bbox in figure coordinates
    #     """
    #     self.fig.canvas.draw()
    #     renderer = self.fig.canvas.get_renderer()
    #
    #     # Step 1: Collect bbox info and axis spans
    #     axis_info = []
    #     for ax in self.axes:
    #         ss = ax.get_subplotspec()
    #         r0, r1 = ss.rowspan.start, ss.rowspan.stop
    #         c0, c1 = ss.colspan.start, ss.colspan.stop
    #
    #         bbox_disp = ax.get_tightbbox(renderer)
    #         bbox_fig = bbox_disp.transformed(self.fig.transFigure.inverted())
    #
    #         axis_info.append({
    #             'ax': ax,
    #             'rows': list(range(r0, r1)),
    #             'cols': list(range(c0, c1)),
    #             'bbox': bbox_fig,
    #         })
    #
    #     # Step 2: More precise edges by start/end of spans
    #     col_lefts = {}
    #     col_rights = {}
    #     row_bottoms = {}
    #     row_tops = {}
    #
    #     for info in axis_info:
    #         bbox = info['bbox']
    #         cols = info['cols']
    #         rows = info['rows']
    #         c_start, c_end = cols[0], cols[-1]
    #         r_start, r_end = rows[0], rows[-1]
    #
    #         # Only use start of span for left/bottom, end for right/top
    #         col_lefts.setdefault(c_start, []).append(bbox.x0)
    #         col_rights.setdefault(c_end, []).append(bbox.x1)
    #         row_bottoms.setdefault(r_start, []).append(bbox.y0)
    #         row_tops.setdefault(r_end, []).append(bbox.y1)
    #
    #     # Step 3: Compute shared edges for each row and column
    #     col_lefts = {c: min(vals) for c, vals in col_lefts.items()}
    #     col_rights = {c: max(vals) for c, vals in col_rights.items()}
    #     row_bottoms = {r: min(vals) for r, vals in row_bottoms.items()}
    #     row_tops = {r: max(vals) for r, vals in row_tops.items()}
    #
    #     # Step 4: Build aligned bounding boxes for each axis
    #     aligned_bboxes = {}
    #     for info in axis_info:
    #         left = min(col_lefts[c] for c in info['cols'])
    #         right = max(col_rights[c] for c in info['cols'])
    #         bottom = min(row_bottoms[r] for r in info['rows'])
    #         top = max(row_tops[r] for r in info['rows'])
    #
    #         aligned_bboxes[info['ax']] = mtransforms.Bbox.from_extents(left, bottom, right, top)
    #
    #     return aligned_bboxes
    #
    # def draw_aligned_grid_boxes(self, color='red'):
    #     aligned = self.get_aligned_grid_bounding_boxes()
    #     for bbox in aligned.values():
    #         self.fig.patches.append(patches.Rectangle(
    #             (bbox.x0, bbox.y0),
    #             bbox.width, bbox.height,
    #             transform=self.fig.transFigure,
    #             edgecolor=color,
    #             facecolor='none',
    #             linewidth=1
    #         ))
    #
    # def add_panel_labels(self, fontsize=32, fontfamily='arial', dx=-0.015, dy=0.03):
    #     aligned = self.get_aligned_grid_bounding_boxes()
    #     for ax, label in zip(self.axes, self.axis_labels):
    #         bbox = aligned[ax]
    #         x = bbox.x0 + dx
    #         y = bbox.y1 + dy
    #         text = self.fig.text(
    #                 x, y, label,
    #                 fontsize=fontsize,
    #                 verticalalignment='top',
    #                 horizontalalignment='left',
    #                 fontfamily=fontfamily
    #             )

    # def draw_ax_label(self, ax, ax_label, fontsize=30, fontfamily='arial', dx=-0.2, dy=0.3):
    #     aligned = self.get_aligned_grid_bounding_boxes()
    #     bbox = aligned[ax]
    #
    #     # Start position: top-left corner of aligned bbox in figure coords
    #     x0, y1 = bbox.x0, bbox.y1
    #
    #     # Convert offset in pixels to figure coordinates
    #     renderer = self.fig.canvas.get_renderer()
    #     inv = self.fig.transFigure.inverted()
    #     offset_disp = self.fig.dpi_scale_trans.transform((dx, dy))
    #     offset_fig = inv.transform(offset_disp) - inv.transform((0, 0))
    #
    #     x = x0 + offset_fig[0]
    #     y = y1 + offset_fig[1]
    #
    #     text = self.fig.text(
    #         x, y, ax_label,
    #         fontsize=fontsize,
    #         verticalalignment='top',
    #         horizontalalignment='left',
    #         fontfamily=fontfamily
    #     )
    #     return text

        # def update_on_draw(event):
        #     renderer = event.renderer
        #     bbox = ax.get_tightbbox(renderer)
        #     bbox_in_inches = bbox.transformed(fig.dpi_scale_trans.inverted())
        #
        #     fig_width, fig_height = fig.get_size_inches()
        #     left = bbox_in_inches.x0 / fig_width
        #     top = (bbox_in_inches.y0 + bbox_in_inches.height) / fig_height
        #
        #     # Add offset in figure coords (dx/dy in points converted to inches, then to figure rel)
        #     x_offset = dx / 72 / fig_width
        #     y_offset = dy / 72 / fig_height
        #
        #     text.set_position((left - x_offset, top + y_offset))
        #
        # fig.canvas.mpl_connect('draw_event', update_on_draw)
        # fig.canvas.draw()



        # def update_on_draw(event):
        #     aligned = self.get_aligned_grid_bounding_boxes()
        #     renderer = event.renderer
        #     bbox = ax.get_tightbbox(renderer)
        #     bbox_in_inches = bbox.transformed(self.fig.dpi_scale_trans.inverted())
        #
        #     fig_width, fig_height = self.fig.get_size_inches()
        #     left = bbox_in_inches.x0 / fig_width
        #     top = (bbox_in_inches.y0 + bbox_in_inches.height) / fig_height
        #
        #     # Add offset in figure coords (dx/dy in points converted to inches, then to figure rel)
        #     x_offset = dx / 72 / fig_width
        #     y_offset = dy / 72 / fig_height
        #
        #     text.set_position((left - x_offset, top + y_offset))
        #
        # self.fig.canvas.mpl_connect('draw_event', update_on_draw)
        # self.fig.canvas.draw()

    # aligned = self.get_aligned_grid_bounding_boxes()
    # bbox = aligned[ax]
    #
    # left = bbox.x0
    # bottom = bbox.y0
    # width = bbox.width
    # height = bbox.height