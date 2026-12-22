"""Hazard detection from event frames for underwater vehicles.

Modules
-------
events     conversion of still RGB images into event frames
degrade    turbidity model and image statistics
roles      role tables that map detector classes to roles
relations  NEAR and ABOVE between two boxes
rules      rules R1 (obstruction) and R2 (entanglement)
tiers      alert, warning or no output for each frame
labels     ground truth and detections
metrics    box overlap, Wilson intervals and image-level hazard counts
coverage   share of each object box that receives events
"""

__version__ = "1.0.0"
