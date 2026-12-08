from OpenGL.GL import *
import os



def compile_shader(source, shader_type):
    """Compile one shader and release its handle if any compilation step fails."""
    shader = glCreateShader(shader_type)
    if not shader:
        raise RuntimeError(f"Shader creation failed ({shader_type})")
    try:
        glShaderSource(shader, source)
        glCompileShader(shader)
        if not glGetShaderiv(shader, GL_COMPILE_STATUS):
            info_log = glGetShaderInfoLog(shader).decode('utf-8', 'replace')
            raise RuntimeError(f"Shader compilation failed ({shader_type}): {info_log}")
        return shader
    except Exception as error:
        try:
            glDeleteShader(shader)
        except Exception as cleanup_error:
            error.add_note(f"Shader cleanup failed: {cleanup_error!r}")
        raise


def load_and_compile_shader(filename, shader_type):
    # Pobranie ścieżki katalogu skryptu
    script_dir = os.path.dirname(os.path.abspath(__file__))
    shader_path = os.path.join(script_dir, filename)
    
    if not os.path.isfile(shader_path):
        raise FileNotFoundError(f"Shader file '{filename}' not found in '{script_dir}'")
    
    # Wczytanie kodu shadera z pliku
    with open(shader_path, 'r', encoding='utf-8') as file:
        shader_source = file.read()
    
    # Kompilacja shadera
    return compile_shader(shader_source, shader_type)

def create_program(vertex_shader_name=None, geometry_shader_name=None, fragment_shader_name=None):
    """Link named shaders and release intermediate shader handles on every path."""
    shader_program = glCreateProgram()
    if not shader_program:
        raise RuntimeError("Shader program creation failed")
    shaders = []
    failure = None
    cleanup_errors = []

    try:
        if vertex_shader_name:
            vertex_shader = load_and_compile_shader(vertex_shader_name, GL_VERTEX_SHADER)
            if not vertex_shader:
                raise RuntimeError("Vertex shader creation returned zero")
            shaders.append(vertex_shader)

        if geometry_shader_name:
            geometry_shader = load_and_compile_shader(geometry_shader_name, GL_GEOMETRY_SHADER)
            if not geometry_shader:
                raise RuntimeError("Geometry shader creation returned zero")
            shaders.append(geometry_shader)

        if fragment_shader_name:
            fragment_shader = load_and_compile_shader(fragment_shader_name, GL_FRAGMENT_SHADER)
            if not fragment_shader:
                raise RuntimeError("Fragment shader creation returned zero")
            shaders.append(fragment_shader)

        for shader in shaders:
            glAttachShader(shader_program, shader)

        glLinkProgram(shader_program)

        if not glGetProgramiv(shader_program, GL_LINK_STATUS):
            info_log = glGetProgramInfoLog(shader_program)
            raise Exception(f"Error linking shaders:\n{info_log.decode()}")

    except Exception as error:
        failure = error
        # Jeśli cokolwiek pójdzie nie tak - czyścimy program
        try:
            glDeleteProgram(shader_program)
        except Exception as cleanup_error:
            error.add_note(f"Program cleanup failed: {cleanup_error!r}")
        raise

    finally:
        for shader in shaders:
            try:
                glDeleteShader(shader)
            except Exception as cleanup_error:
                if failure is not None:
                    failure.add_note(f"Shader cleanup failed: {cleanup_error!r}")
                else:
                    cleanup_errors.append(cleanup_error)

    if cleanup_errors:
        try:
            glDeleteProgram(shader_program)
        except Exception as cleanup_error:
            cleanup_errors[0].add_note(f"Program cleanup failed: {cleanup_error!r}")
        raise cleanup_errors[0]

    return shader_program
