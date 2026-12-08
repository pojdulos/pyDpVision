# -*- coding: utf-8 -*-
"""
Created on Sat Nov 25 13:15:53 2023

@author: darek
"""

from .annotation import Annotation
import OpenGL.GL as gl
import numpy as np

class AnnotationPath(Annotation):
	def __init__(self, points=None, parent=None, closed=False):
		Annotation.__init__(self, parent)
		self.m_width = 1.0
		self.closed = bool(closed)
		self.m_points = []
		if points is not None:
			array = np.asarray(points, dtype=np.float64)
			if array.size == 0:
				array = np.empty((0, 3), dtype=np.float64)
			if array.ndim != 2 or array.shape[1] != 3 or not np.all(np.isfinite(array)):
				raise ValueError("points must be finite coordinates with shape (N, 3)")
			self.m_points = array.tolist()

	def addPoint(self, point):
		array = np.asarray(point, dtype=np.float64)
		if array.shape != (3,) or not np.all(np.isfinite(array)):
			raise ValueError("point must be a finite coordinate with shape (3,)")
		self.m_points.append(array.tolist())

	def renderSelf(self):
		gl.glPushMatrix()
		gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
	
		gl.glDisable(gl.GL_TEXTURE_2D)
		gl.glPolygonMode(gl.GL_FRONT, gl.GL_LINE)
		gl.glPolygonMode(gl.GL_BACK, gl.GL_LINE)

		gl.glEnable(gl.GL_COLOR_MATERIAL)
		gl.glColorMaterial(gl.GL_FRONT_AND_BACK, gl.GL_AMBIENT_AND_DIFFUSE)
	
		if self.checked:
			gl.glColor4ub(self.m_selcolor.red(),self.m_selcolor.green(),self.m_selcolor.blue(),self.m_selcolor.alpha())
		else:
			gl.glColor4ub(self.m_color.red(),self.m_color.green(),self.m_color.blue(),self.m_color.alpha())

		gl.glLineWidth(self.m_width)

		gl.glBegin(gl.GL_LINE_LOOP if self.closed else gl.GL_LINE_STRIP)

		for point in self.m_points:
			gl.glVertex3fv(point)
		
		gl.glEnd()
		
		gl.glDisable(gl.GL_COLOR_MATERIAL)
			
		gl.glPopAttrib()
		gl.glPopMatrix()
