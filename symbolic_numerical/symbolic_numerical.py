import pandas as pd
import os
import xml.etree.ElementTree as ET

def generate_svg_sequence(
    svgs, counts, 
    output_filename="sequence.svg",
    element_folder="elements", 
    output_folder="results",
    spacing=1000, font_size=160, x_spacing=40, margin=20
):
    """
    Generates a single horizontal SVG sequence composed of:
        count × image  [spacing]  count × image ...
    with proper margins to prevent clipping.

    Parameters:
        svgs (list of str): List of SVG filenames
        counts (list of int): List of numeric labels corresponding to each SVG
        output_filename (str): Name of the output SVG file
        element_folder (str): Folder where the input SVGs are located
        output_folder (str): Folder where output SVGs will be saved
        spacing (int): Horizontal space between each SVG block
        font_size (int): Size of numeric labels
        x_spacing (int): Space between number and image
        margin (int): Margin around the SVG sequence
    """

    # Check input lengths
    if len(svgs) != len(counts):
        raise ValueError("SVG list and counts list must have the same length.")
    
    svg_roots = []  # Store parsed SVG XML trees
    widths = []     # Store original widths
    heights = []    # Store original heights
    
    # --- Load SVG files and extract their dimensions ---
    for svg_file in svgs:
        path = os.path.join(element_folder, svg_file)
        tree = ET.parse(path)
        root = tree.getroot()
        svg_roots.append(root)
        
        # Determine width and height
        if 'viewBox' in root.attrib:
            _, _, w, h = map(float, root.attrib['viewBox'].split())
        else:
            w = float(root.get('width').replace('px',''))
            h = float(root.get('height').replace('px',''))
        widths.append(w)
        heights.append(h)
    
    # --- Scale all SVGs to the same height ---
    max_height = max(heights)
    scales = [max_height / h for h in heights]
    scaled_widths = [w * s for w, s in zip(widths, scales)]
    
    # Space taken by numbers + margin
    text_margin = font_size * 1.2 + x_spacing

    # Total dimensions of the new SVG
    total_width = sum([text_margin + w + spacing for w in scaled_widths]) - spacing + 2*margin
    total_height = max_height + 2*margin
    
    # --- Create new SVG root ---
    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)  # Avoid namespace prefixes in output
    new_svg = ET.Element(
        "{%s}svg" % svg_ns,
        width=str(total_width),
        height=str(total_height),
        viewBox=f"0 0 {total_width} {total_height}"
    )
    
    # --- Helper function: add a scaled SVG image at x_offset ---
    def add_svg_content(src_root, target_root, x_offset, scale):
        g = ET.Element(
            "{%s}g" % svg_ns, 
            transform=f"translate({x_offset},{margin}) scale({scale})"
        )
        for child in list(src_root):
            g.append(child)
        target_root.append(g)
    
    # --- Helper function: add a number label ---
    def add_count(target_root, x, y, count, x_spacing):
        text_number = ET.Element(
            "{%s}text" % svg_ns,
            x=str(x),
            y=str(y),
            fill="black",
            style=f"font-size:{font_size*0.2}px; "
                  f"font-family:Arial; font-weight:bold; "
                  f"dominant-baseline:middle; text-anchor:end;"
        )
        text_number.text = str(count)
        target_root.append(text_number)
        
    # --- Add SVGs and numbers sequentially ---
    x_cursor = margin
    for root, scale, w, count in zip(svg_roots, scales, scaled_widths, counts):
        # Add number label
        add_count(new_svg, x=x_cursor + text_margin*1.1, y=(total_height/2), count=count, x_spacing=x_spacing)
        # Add the scaled SVG
        add_svg_content(root, new_svg, x_offset=x_cursor + text_margin + x_spacing, scale=scale)
        # Move cursor to next position
        x_cursor += text_margin + w + spacing
    
    # --- Save final SVG ---
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, output_filename)
    ET.ElementTree(new_svg).write(output_path)
    print(f"SVG sequence saved as {output_path}")


def generate_stimuli_from_excel(
    excel_path, element_folder="elements", output_folder="results",
    spacing=400, font_size=160, x_spacing=40, margin=50
):
    """
    Generates three types of stimuli per Excel row:
        1. study stimuli
        2. related stimuli
        3. new stimuli (reversed order)
    Each stimulus is properly framed with margins.
    """

    # Read Excel with stimulus info
    df = pd.read_excel(excel_path)
    
    # Loop over each row
    for idx, row in df.iterrows():
        left_svg = row['left_svg']
        right_svg = row['right_svg']
        
        # --- Study stimuli ---
        svgs_study = [left_svg, right_svg]
        counts_study = [row['study_left'], row['study_right']]
        generate_svg_sequence(
            svgs_study, counts_study,
            output_filename=f"row{idx+1}_study.svg",
            element_folder=element_folder,
            output_folder=output_folder,
            spacing=spacing, font_size=font_size, x_spacing=x_spacing, margin=margin
        )
        
        # --- Related stimuli ---
        svgs_related = [left_svg, right_svg]
        counts_related = [row['related_left'], row['related_right']]
        generate_svg_sequence(
            svgs_related, counts_related,
            output_filename=f"row{idx+1}_related.svg",
            element_folder=element_folder,
            output_folder=output_folder,
            spacing=spacing, font_size=font_size, x_spacing=x_spacing, margin=margin
        )
        
        # --- New stimuli---
        svgs_new = [left_svg, right_svg]
        counts_new = [row['new_left'], row['new_right']]
        generate_svg_sequence(
            svgs_new, counts_new,
            output_filename=f"row{idx+1}_new.svg",
            element_folder=element_folder,
            output_folder=output_folder,
            spacing=spacing, font_size=font_size, x_spacing=x_spacing, margin=margin
        )


# --- Execute stimulus generation ---
generate_stimuli_from_excel("stimuli_counts.xlsx")
