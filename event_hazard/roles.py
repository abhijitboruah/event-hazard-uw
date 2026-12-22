"""Role tables of the domain knowledge graph.

Each detector class is linked to one of four roles by an is-a relation. The rules are
written over roles, so a new dataset needs only a new table. A class without an entry has
no role and takes no part in the rules.
"""

SEACLEAR_CLASSES = [
    "can_metal", "tarp_plastic", "container_plastic", "bottle_plastic", "tube_cement",
    "plant", "container_middle_size_metal", "animal_etc", "animal_sponge", "bottle_glass",
    "wreckage_metal", "unknown_instance", "pipe_plastic", "net_plastic", "animal_shells",
    "rope_fiber", "animal_urchin", "cup_plastic", "brick_clay", "bag_plastic",
    "sanitaries_plastic", "clothing_fiber", "cup_ceramic", "boot_rubber", "tire_rubber",
    "jar_glass", "rov_cable", "rov_tortuga", "branch_wood", "furniture_wood",
    "snack_wrapper_plastic", "lid_plastic", "cardboard_paper", "rope_plastic", "cable_metal",
    "animal_fish", "snack_wrapper_paper", "rov_vehicle_leg", "rov_bluerov", "animal_starfish",
]

COU_CLASSES = [
    "Unknown Instance", "Scissors", "Plastic Cup", "Metal Rod", "Fork", "Bottle", "Soda Can",
    "Case", "Plastic Bag", "Cup", "Goggles", "Flipper", "LoCo", "Aqua", "Pipe", "Snorkel",
    "Spoon", "Lure", "Screwdriver", "Car", "Tripod", "ROV", "Knife", "Dive Weight",
]

# rov_cable is the vehicle's own tether, so it has no role.
# rov_vehicle_leg is part of the vehicle that carries the camera.
SEACLEAR_ROLES = {
    "rov": {"rov_tortuga", "rov_vehicle_leg", "rov_bluerov"},
    "flexible": {"net_plastic", "rope_fiber", "rope_plastic", "cable_metal",
                 "clothing_fiber", "bag_plastic"},
    "large": {"wreckage_metal", "furniture_wood", "tire_rubber", "branch_wood",
              "container_plastic", "container_middle_size_metal"},
    "diver_gear": set(),
}

# The COU car is a toy, a dive weight is small, and pipes and lures do not entangle.
COU_ROLES = {
    "rov": {"ROV", "LoCo", "Aqua"},
    "flexible": {"Plastic Bag"},
    "large": {"Tripod"},
    "diver_gear": {"Goggles", "Flipper", "Snorkel"},
}

ROLES = {"seaclear": SEACLEAR_ROLES, "cou": COU_ROLES}
CLASSES = {"seaclear": SEACLEAR_CLASSES, "cou": COU_CLASSES}


def role_of(cls, roles):
    """Role of a class name, or None."""
    for role, members in roles.items():
        if cls in members:
            return role
    return None
