import os
import xml.etree.ElementTree as ET
import random
import math

# Create a folder called "results" if it does not already exist
# This prevents an error if the folder is already there
os.makedirs("results", exist_ok=True)


def parse_svg(file_path):
    """
    Loads an SVG file and reads its size.
    Returns:
    - root element of the SVG
    - original width
    - original height
    """
    tree = ET.parse(file_path)
    root = tree.getroot()

    # Try to read size from viewBox (preferred method)
    viewBox = root.attrib.get('viewBox')
    if viewBox:
        min_x, min_y, w, h = map(float, viewBox.split())
    else:
        # If no viewBox, read width and height directly
        w = float(root.attrib.get('width', '100').replace('px',''))
        h = float(root.attrib.get('height', '100').replace('px',''))
        min_x, min_y = 0, 0

    return root, w, h


def generate_circle_cluster(root, w_orig, h_orig, 
                             n_elements, R, radius, 
                             box_width, box_height,
                             density_shift=0.966,
                             min_fraction=0.04,    
                             max_density=0.96,
                             rx_factor=0.99,
                             ry_factor=0.73,
                             irregularity=0.3):
    """
    Creates one cluster (cloud) of elements inside a defined box.
    
    - Elements are scaled to size R.
    - They are placed in an elliptical area.
    - Overlapping is prevented.
    - Small random shifts make the cloud look natural.
    """

    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)

    # Scale element proportionally to desired size R
    scale = R / h_orig
    scaled_w = w_orig * scale
    scaled_h = h_orig * scale

    # Center of the cluster box
    cx = box_width / 2
    cy = box_height / 2

    # If radius not provided, calculate automatically
    if radius is None:
        radius = min(box_width, box_height)/2 - max(scaled_w, scaled_h)/2

    # Function to check if two elements overlap
    def overlap(x1, y1, x2, y2):
        return not (x1 + scaled_w <= x2
                    or x1 >= x2 + scaled_w
                    or y1 + scaled_h <= y2
                    or y1 >= y2 + scaled_h)

    positions = []
    attempts = 0

    # Try placing elements until all are placed or max attempts reached
    while len(positions) < n_elements and attempts < 10000:

        # Control how dense the cluster is (center vs edges)
        u = random.uniform(0, 1)
        r_fraction = min_fraction + (1 - min_fraction) * (u ** (1/density_shift))
        r_fraction = r_fraction * max_density + (1 - max_density)
        r = radius * math.sqrt(r_fraction)

        # Random angle
        angle = random.uniform(0, 2 * math.pi)

        # Elliptical coordinates
        x = cx + r * math.cos(angle) * rx_factor
        y = cy + r * math.sin(angle) * ry_factor

        # Add small random shift for natural look
        x += random.uniform(-irregularity, irregularity) * radius
        y += random.uniform(-irregularity, irregularity) * radius

        # Center the element
        x -= scaled_w / 2
        y -= scaled_h / 2

        # Keep element inside the box
        x = max(0, min(x, box_width - scaled_w))
        y = max(0, min(y, box_height - scaled_h))

        # Check overlap
        ok = True
        for px, py in positions:
            if overlap(x, y, px, py):
                ok = False
                break

        # If no overlap, save position
        if ok:
            positions.append((x, y))

        attempts += 1

    # Create SVG groups for each positioned element
    elements = []
    for x, y in positions:
        transform = f"translate({x},{y}) scale({scale})"
        g = ET.Element("{%s}g" % svg_ns, transform=transform)

        # Copy original SVG content into the new group
        for child in list(root):
            g.append(child)

        elements.append(g)

    return elements


def auto_R_radius(n_elements, cluster_size, max_fraction=0.1):
    """
    Automatically estimates element size (R) and cluster radius
    based on number of elements.
    """
    R = cluster_size * max_fraction
    radius = min(cluster_size/2, R * math.sqrt(n_elements) * 1.5)
    return R, radius


def create_two_clusters(
        file_left, file_right,
        output_name="two_clusters.svg",
        n_elements_left=5, n_elements_right=5,
        R_left=400, R_right=400,
        radius_left=None, radius_right=None,
        cluster_width=350, cluster_height=350,
        spacing=None,
        density_shift=1.0,
        min_fraction=0.0,
        max_density=0.97
):
    """
    Creates a final SVG with two clusters:
    - left cluster
    - right cluster
    
    Each cluster contains a given number of elements.
    """

    # Load left and right SVG files
    rootL, wL, hL = parse_svg(file_left)
    rootR, wR, hR = parse_svg(file_right)

    # Default spacing between clusters
    if spacing is None:
        spacing = cluster_width * 0.5

    # Calculate total size of final SVG
    total_width = cluster_width * 2 + spacing
    total_height = cluster_height

    svg_ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", svg_ns)

    main_svg = ET.Element(
        "{%s}svg" % svg_ns,
        width=str(total_width),
        height=str(total_height)
    )

    # If radius not provided, estimate automatically
    if radius_left is None or radius_right is None:
        _, r_left = auto_R_radius(n_elements_left, cluster_width)
        _, r_right = auto_R_radius(n_elements_right, cluster_width)
        radius_left = radius_right = max(r_left, r_right)

    # Generate left cluster
    clusterL = generate_circle_cluster(
        rootL, wL, hL,
        n_elements=n_elements_left,
        R=R_left,
        radius=radius_left,
        box_width=cluster_width,
        box_height=cluster_height,
        density_shift=density_shift,
        min_fraction=min_fraction,
        max_density=max_density
    )

    # Generate right cluster
    clusterR = generate_circle_cluster(
        rootR, wR, hR,
        n_elements=n_elements_right,
        R=R_right,
        radius=radius_right,
        box_width=cluster_width,
        box_height=cluster_height,
        density_shift=density_shift,
        min_fraction=min_fraction,
        max_density=max_density
    )

    # Add left cluster to final SVG
    for g in clusterL:
        old = g.attrib["transform"]
        g.attrib["transform"] = f"translate(0,0) " + old
        main_svg.append(g)

    # Add right cluster with horizontal shift
    for g in clusterR:
        old = g.attrib["transform"]
        g.attrib["transform"] = f"translate({cluster_width + spacing},0) " + old
        main_svg.append(g)

    # Save final file
    output_path = output_name  
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ET.ElementTree(main_svg).write(output_path)

    print(f"File saved: {output_path}")
