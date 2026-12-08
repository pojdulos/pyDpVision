"""Plugin namespace; importing it must not create application objects.

Plugin discovery and activation are explicitly performed by main.py. Cached
numerical functions can import this namespace from a worker thread while
unpickling their module references, so imports must remain free of GUI effects.
"""
