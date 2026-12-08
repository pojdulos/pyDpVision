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
- `checked()`: live scene objects whose independent workspace checkboxes are
  checked, traversed in deterministic root-first depth-first scene order.
  Checked descendants are included even when their parent is unchecked;
  unchecked descendants are not inferred from a checked parent.
- `console_help()`: show this concise usage and safety information in the console.

These helpers read application state when called, so later commands see changes
to the selection and workspace. They do not create detached geometry copies.
Objects added with `AP.addObject()` use the host workspace and update its tree
and views through the normal application mechanism.

## Running Python files

Use **Run Script...** to select a `.py` file. **Run Last** rereads the most
recently selected file from disk, so saved external edits are used immediately.
The same operation is available as `run(path)` in the console:

```python
run("D:/scripts/test_splitting.py")
print(ra.report)
```

Scripts execute as complete source files in the existing persistent namespace.
They can use `AP`, `dpVision`, `np`, `scene()`, `selected()`, `current()`,
`checked()`, and variables and imports already created by console commands. New
variables, functions and imports remain available afterward. The file is reread
on each execution and supports Python encoding declarations and Unicode paths. During
execution, `__file__` is the selected file's absolute path and `__name__` is
temporarily set to `"__main__"`; the prior values are restored even after an
error. Compilation uses that filename, so syntax and runtime tracebacks point
to the script and line. File, decoding, syntax and runtime errors appear in the
console, which remains usable afterward. Script execution is rejected while an
interactive compound statement is incomplete or another command/script is
running. The runner restores its temporary globals and output redirection; it
does not change the process working directory, `sys.path`, or `sys.argv`.

## Entering commands

**Step** and Enter execute and remove the first logical line in the input
editor, regardless of cursor position, using Python's interactive continuation
rules. An incomplete suite keeps a `...` prompt. **Run** and Ctrl+Enter compile
and execute the entire editor buffer as one Python source unit, supporting
internal blank lines, nested suites, dedentation, expressions, strings, and
multiple statements with or without a final newline. A Run buffer is compiled
before execution, so syntax errors do not execute earlier statements. Runtime
errors can leave effects from preceding statements. A lone expression displays
its value; expressions inside a larger Run buffer execute normally without
interactive display. Run and Step use Python's standard `sys.displayhook` for
displayed expressions, so the last non-`None` result updates Python's
`builtins._` just as in a normal interactive interpreter. `_` is not stored in
the console's globals dictionary; Python's display hook owns that value.

Run is refused while a Step continuation is pending and leaves the editor
contents untouched. Complete the interactive block with Step (including a
blank line) or click **Cancel Pending** to discard the incomplete block.
Shift+Enter inserts a newline without executing. Up and Down recall coherent
Run entries and Step entries; paste never executes automatically. The **Echo
code** checkbox is on by default and persists as `pythonConsole/echoCode` in
QSettings. When enabled, Run displays the exact submitted source, including
indentation and blank lines. When disabled, Run displays a concise line-count
marker. Step always displays the submitted line. **Run Script...** and **Run
Last** display the script path without printing file contents. Variables and
imports persist until the application exits. Clear Output clears only visible
text, not variables or history.

Use the layout selector to choose **Top / Bottom**, **Side by side**, or **Tabs**.
Top / Bottom remains the default, with output above input. Side by side puts
input on the left and output on the right. Tabs expose the same single Input and
Output widgets on separate pages. Switching layouts preserves editor contents,
selection and cursor, output text, interpreter state, pending Step continuation,
history, Echo code, and the last script path; it does not restart the session.
The selected layout persists in QSettings. Invalid values fall back to Top /
Bottom. In Tabs, accepted Run / Ctrl+Enter submissions and accepted **Run
Script...** or **Run Last** executions show Output and focus it. Step does not
switch tabs. Syntax errors and rejected submissions leave the selected tab
unchanged. `run(path)` called from source follows its caller's tab behavior.

The split sizes are saved independently for Top / Bottom and Side by side, so
changing orientation does not replace the other orientation's proportions. The
existing `pythonConsole/splitterSizes` value remains supported as the legacy
Top / Bottom setting and is updated while that layout is active. Missing or
invalid values use safe defaults. The splitter remains above the button rows.

**Keep input** is off by default and persists in QSettings. When enabled, Run /
Ctrl+Enter leaves accepted source in the editor, so it can be edited and run
again. Runtime exceptions still count as accepted execution and therefore keep
the source when this option is enabled; completed side effects are not rolled
back. Syntax errors and rejected Run requests preserve source regardless of the
option. Keep input does not affect Step / Enter, scripts, history, Echo code, or
expression display.

Execution actions remain on the first compact control row. Output utilities,
Echo code, Keep input, and the layout selector share the second row; Copy,
Clear, and Help use compact tool buttons with descriptive tooltips.

A `run(path)` call included in a compound statement executes when the complete
statement is submitted through Step or Run. A standalone `run(path)` expression
also works through either control. Requests through **Run Script...** and **Run
Last** are rejected while the interactive statement is incomplete. Script
failures restore temporary `__file__` and `__name__` values, output streams and
execution guards, leaving the console usable.

Step expressions display their result. A lone Run expression displays its
result. `print()` output, syntax errors and runtime tracebacks appear in the
output area. Standard output and error are redirected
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
running process. Commands and scripts execute synchronously on the GUI thread.
Expensive Python code can temporarily block the interface. There is no remote
command endpoint, background executor, debugger, or persistent script storage.

## Script examples

Save the following as a Python file and run it using **Run Script...**:

```python
objects = selected()
print([type(obj).__name__ for obj in objects])
```

## Manual check in a running application

1. Choose **Window > Python Console**.
2. Enter `2 + 2` and press Enter. Then enter `print("console ready")` and press
   Enter.
3. Run `from dpVision.meshops import intersect_mesh_plane`.
4. Highlight one Mesh and run `objects = selected()`. Check a different nested
   object and confirm `checked()` returns it independently of the highlight.
5. Run `path = dpVision.AnnotationPath([[0, 0, 0], [1, 0, 0]])` and
   `AP.addObject(path)`. Confirm the path appears in the workspace and scene.
6. Hide the dock from the menu, reopen it, and evaluate `path`.
7. Use **Run Script...** on a locally saved example script, then
   evaluate a variable created by the script. Edit and save the file, click
   **Run Last**, and confirm the updated value appears.
8. Enter `if True:` without completing the block and verify **Run Last** reports
   that the pending command must finish. Complete it with a blank line.
9. Use Run on a buffer containing `run("D:/scripts/test.py")`, then test
   `run(path)` as a sole expression and through Step. Confirm script paths are
   displayed without dumping script source.
10. Toggle **Echo code** off and Run a multiline snippet; confirm only a marker
    is displayed. Step a line and confirm it is still echoed. Toggle Echo code
    on again, restart the application, and confirm the setting persists.
11. Run a nested function definition with internal blank lines and a following
    assignment. Confirm it executes as one unit and the source indentation is
    preserved in output. Start an incomplete Step block, try Run, confirm input
    remains intact, then use Cancel Pending.
12. Run `1 / 0`, confirm the traceback appears, then Run `3 * 3` to confirm the
    console continues to accept commands.
13. Paste multiple lines and confirm they do not run automatically. Press
    Shift+Enter and confirm it inserts a newline. Evaluate `40 + 2` through Run
    and Step and confirm both display `42` and update Python's `builtins._`.
    Recall the multiline Run buffer with Up.
14. Change layouts repeatedly, including while a Step block is pending. Confirm
    the input and output contents, namespace, history, and pending block remain
    intact. In Tabs, Run should switch to Output; Step and a rejected Run should
    stay on the current tab.
15. Enable **Keep input**, Run a source assignment, edit it, and Run again.
    Confirm the source remains after a runtime exception. Disable the option and
    confirm Run clears the editor; Step still removes only its first line.
16. Resize both splitter layouts independently, switch between them, hide and
    reopen the dock, and restart the application. Confirm each orientation
    restores its own proportions and the selected layout persists.
