# Integrated Python Console

Open the console from **Window > Python Console**. It appears as a dock at the
bottom of the main window and can be moved, resized, hidden, or reopened from the
same menu. Its variables and command history remain available while it is
hidden.

The console runs trusted Python code inside the pyDpVision application process.
Commands can access the application and the same live scene objects as the GUI.
The initial namespace contains:

- `AP`: the pyDpVision application context singleton.
- `dpVision`: the imported `dpVision` package.
- `np`: NumPy.
- `scene()`: the live list of root objects in `AP.mainWin.workspace.m_data`.
  It does not recursively traverse children.
- `selected()`: live object instances currently selected in the workspace tree.
- `current()`: the current object in the workspace, or `None`.
- `console_help()`: show this concise usage and safety information in the console.

These helpers read application state when called, so later commands see changes
to the selection and workspace. They do not create detached geometry copies.
Objects added with `AP.addObject()` use the host workspace and update its tree
and views through the normal application mechanism.

## Entering commands

Press Enter to execute and remove the first logical line in the input editor,
regardless of the cursor position. The console uses Python's interactive
execution rules; an incomplete suite keeps a `...` continuation prompt.
Shift+Enter inserts a newline. Ctrl+Enter submits the editor's lines in order.
A multiline compound statement submitted with Ctrl+Enter may need a terminating
blank line to finish the suite. Up and Down recall command history, and the
input supports ordinary text editing, selection, copy and paste. Variables and
imports persist until the application exits. Clear Output clears only visible
text, not variables or history.

The accepted input behavior follows the console's command-oriented model. A
future optional editor-oriented mode could make Enter insert a newline and use
Ctrl+Enter to execute the buffer.

Expressions display their result. `print()` output, syntax errors and runtime
tracebacks appear in the output area. Standard output and error are redirected
process-wide while one console command runs and are restored afterward. Other
threads that write to process output during that brief interval may also be
captured.

## Examples

```python
2 + 2
print("Hello from pyDpVision")
from dpVision.meshops import intersect_mesh_plane
mesh = selected()[0]
result = intersect_mesh_plane(mesh, origin=[0, 0, 0], normal=[0, 0, 1])
len(result.contours)
from dpVision import AnnotationPath
path = AnnotationPath([[0, 0, 0], [1, 0, 0]])
AP.addObject(path)
```

The console is a developer tool, not a sandbox. It can read and modify files,
call application APIs, and execute arbitrary code with the permissions of the
running process. Commands execute synchronously on the GUI thread. Expensive
Python commands can temporarily block the interface. There is no remote command
endpoint, background executor, debugger, or persistent script storage.

## Manual check in a running application

1. Choose **Window > Python Console**.
2. Enter `2 + 2` and press Enter. Then enter `print("console ready")` and press
   Enter.
3. Run `from dpVision.meshops import intersect_mesh_plane`.
4. Select a Mesh in the workspace tree and run `objects = selected()` followed
   by `type(objects[0]).__name__`.
5. Run `path = dpVision.AnnotationPath([[0, 0, 0], [1, 0, 0]])` and
   `AP.addObject(path)`. Confirm the path appears in the workspace and scene.
6. Hide the dock from the menu, reopen it, and evaluate `path`.
7. Run `1 / 0`, confirm the traceback appears, then run `3 * 3` to confirm the
   console continues to accept commands. Confirm Ctrl+Enter executes editor
   lines sequentially; a compound suite may need a final blank line.
