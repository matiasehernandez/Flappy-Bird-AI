# Compilador y flags
CXX      = g++
CXXFLAGS = `fltk-config --cxxflags` -std=c++11 -O2
LDFLAGS  = `fltk-config --ldflags` -lfltk_images -lpng -lz

# Nombres
TARGET = flappy_ai
SOURCE = flappy_ai.cpp

# Regla principal
all: dirs $(TARGET)

$(TARGET): $(SOURCE)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SOURCE) $(LDFLAGS)

# Crear carpetas necesarias
dirs:
	@mkdir -p "Best Network" Training

# Ejecutar
run: all
	./$(TARGET)

# Limpiar archivos generados
clean:
	rm -f $(TARGET)

# Recompilar desde cero
rebuild: clean all

.PHONY: all clean rebuild dirs run
