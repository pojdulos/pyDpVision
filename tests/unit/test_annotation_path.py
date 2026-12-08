from unittest.mock import patch

import numpy as np

from dpVision.annotationPath import AnnotationPath
from OpenGL import GL


def test_legacy_and_independent_defaults_and_add_point():
	a, b = AnnotationPath(), AnnotationPath()
	a.addPoint([1, 2, 3])
	assert len(a.m_points) == 1 and not b.m_points
	legacy = AnnotationPath([[0, 0, 0], [1, 0, 0]])
	assert np.array_equal(np.asarray(legacy.m_points), [[0, 0, 0], [1, 0, 0]])


def test_numpy_input_and_closed_open_render_modes():
	path = AnnotationPath(np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]]), closed=True)
	assert path.closed and np.asarray(path.m_points).shape == (3, 3)
	with patch("dpVision.annotationPath.gl.glBegin") as begin, \
			patch("dpVision.annotationPath.gl.glVertex3fv"), \
			patch("dpVision.annotationPath.gl.glPushMatrix"), \
			patch("dpVision.annotationPath.gl.glPushAttrib"), \
			patch("dpVision.annotationPath.gl.glDisable"), \
			patch("dpVision.annotationPath.gl.glPolygonMode"), \
			patch("dpVision.annotationPath.gl.glEnable"), \
			patch("dpVision.annotationPath.gl.glColorMaterial"), \
			patch("dpVision.annotationPath.gl.glColor4ub"), \
			patch("dpVision.annotationPath.gl.glLineWidth"), \
			patch("dpVision.annotationPath.gl.glEnd"), \
			patch("dpVision.annotationPath.gl.glPopAttrib"), \
			patch("dpVision.annotationPath.gl.glPopMatrix"):
		path.renderSelf()
		assert begin.call_args.args[0] == GL.GL_LINE_LOOP
		path.closed = False
		path.renderSelf()
		assert begin.call_args.args[0] == GL.GL_LINE_STRIP
