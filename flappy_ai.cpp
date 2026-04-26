#include <FL/Fl.H>
#include <FL/Fl_Double_Window.H>
#include <FL/fl_draw.H>
#include <vector>
#include <string>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>

// ============= CONSTANTES GLOBALES =============
const int SCREEN_WIDTH = 800;
const int SCREEN_HEIGHT = 500;
const int FPS = 60;
const int POPULATION_SIZE = 500;
const double MUTATION_RATE = 0.12;
const double MUTATION_STRENGTH  = 0.8;

// Espacio de búsqueda de parámetros
const double PARAM_A = -1.5;
const double PARAM_B = 1.5;
const double MUTATION_METHOD_PROB = 0.5;
const double POPULATION_DIVERSITY = 0.02;

// Física del pájaro
const double GRAVITY = 0.5;
const double FLAP_POWER = -8.0;
const double MAX_FALL_VEL = 10.0;

// Tuberías
const int PIPE_WIDTH = 52;
const int PIPE_GAP = 130; // espacio entre tubo superior e inferior
const int PIPE_SPACING = 260; // distancia horizontal entre pares de tuberías
const int BIRD_X = 80; // posición X fija del pájaro
const int BIRD_SIZE = 18;

// Gráfico
const int GRAPH_WIDTH = 250;
const int GRAPH_HEIGHT = 150;
const int GRAPH_MARGIN = 20;
const int GRAPH_PADDING = 10;

// ============= PALETA DE COLORES PIXEL-ART =============
#define PX_BG_TOP fl_rgb_color(15, 10, 40) // violeta noche (cielo)
#define PX_BG_BOT fl_rgb_color(20, 40, 20) // verde oscuro (suelo)
#define PX_GROUND_TOP fl_rgb_color(50, 180, 50) // hierba verde neón
#define PX_GROUND_BASE fl_rgb_color(30, 90, 30) // tierra oscura
#define PX_PIPE fl_rgb_color(30, 160, 30) // verde tubo
#define PX_PIPE_DARK fl_rgb_color(15, 90, 15) // sombra tubo
#define PX_PIPE_LIGHT fl_rgb_color(80, 220, 80) // brillo tubo
#define PX_PIPE_CAP fl_rgb_color(20, 130, 20) // borde gorra tubo
#define PX_BIRD fl_rgb_color(255, 210, 0) // amarillo neón pájaro
#define PX_BIRD_WING fl_rgb_color(255, 150, 0) // naranja ala
#define PX_BIRD_EYE fl_rgb_color(255, 255, 255)
#define PX_BIRD_PUPIL fl_rgb_color(10,  10,  10)
#define PX_BIRD_BEAK fl_rgb_color(255, 100,  0)
#define PX_BIRD_DEAD fl_rgb_color(120, 120, 120)
#define PX_ACCENT fl_rgb_color(  0, 200, 255) // cyan eléctrico
#define PX_ACCENT2 fl_rgb_color( 80, 100, 220) // azul eléctrico
#define PX_GREEN_NEON fl_rgb_color(  0, 255, 120) // verde neón (curva)
#define PX_TEXT_BRIGHT fl_rgb_color(200, 230, 255) // blanco azulado
#define PX_TEXT_DIM fl_rgb_color( 80, 120, 180) // azul tenue
#define PX_PANEL_BORDER fl_rgb_color( 0, 160, 220)
#define PX_GRID fl_rgb_color( 22,  36,  76)
#define PX_BG_MID fl_rgb_color( 18,  26,  60)
#define PX_STAR fl_rgb_color(200, 180, 255) // estrellas violáceas

// ============= HISTORIAL GLOBAL =============
std::vector<int> global_score_history;

void save_performance_graph() {
    if (global_score_history.empty()) {
        std::cout << "No hay datos para graficar." << std::endl;
        return;
    }
    std::cout << "Guardando gráfico..." << std::endl;
    std::ofstream data_file("performance_data.txt");
    for (size_t i = 0; i < global_score_history.size(); i++)
        data_file << i + 1 << " " << global_score_history[i] << "\n";
    data_file.close();

    std::ofstream gnuplot_script("plot.gnu");
    gnuplot_script << "set terminal png size 800,600\n";
    gnuplot_script << "set output './Training/training_results.png'\n";
    gnuplot_script << "set title 'Rendimiento Flappy Bird AI'\n";
    gnuplot_script << "set xlabel 'Generacion'\n";
    gnuplot_script << "set ylabel 'Score (tuberias)'\n";
    gnuplot_script << "set grid\n";
    gnuplot_script << "plot 'performance_data.txt' with lines lw 2\n";
    gnuplot_script.close();
    system("gnuplot plot.gnu");
    remove("performance_data.txt");
    remove("plot.gnu");
    std::cout << "Grafico guardado en './Training/training_results.png'" << std::endl;
}

// ============= RED NEURONAL =============
// Entradas (5): dist_x_tuberia, centro_hueco_y, vel_y_pajaro, y_pajaro, gap_size_norm
// Salidas (1): aletear o no (sigmoid > 0.5 => flap)
class NeuralNetwork {
public:
    static const int INPUT_SIZE = 5;
    static const int HIDDEN_SIZE = 8;
    static const int OUTPUT_SIZE = 1;

    double w_ih[INPUT_SIZE][HIDDEN_SIZE];
    double b_h[HIDDEN_SIZE];
    double w_ho[HIDDEN_SIZE][OUTPUT_SIZE];
    double b_o[OUTPUT_SIZE];

    NeuralNetwork() { randomize(); }

    NeuralNetwork(const NeuralNetwork& o) {
        for (int i = 0; i < INPUT_SIZE;  i++)
            for (int j = 0; j < HIDDEN_SIZE; j++)
                w_ih[i][j] = o.w_ih[i][j];
        for (int j = 0; j < HIDDEN_SIZE; j++) {
            b_h[j] = o.b_h[j];
            for (int k = 0; k < OUTPUT_SIZE; k++)
                w_ho[j][k] = o.w_ho[j][k];
        }
        for (int k = 0; k < OUTPUT_SIZE; k++)
            b_o[k] = o.b_o[k];
    }

    NeuralNetwork& operator=(const NeuralNetwork& o) {
        if (this != &o) {
            for (int i = 0; i < INPUT_SIZE;  i++)
                for (int j = 0; j < HIDDEN_SIZE; j++)
                    w_ih[i][j] = o.w_ih[i][j];
            for (int j = 0; j < HIDDEN_SIZE; j++) {
                b_h[j] = o.b_h[j];
                for (int k = 0; k < OUTPUT_SIZE; k++)
                    w_ho[j][k] = o.w_ho[j][k];
            }
            for (int k = 0; k < OUTPUT_SIZE; k++)
                b_o[k] = o.b_o[k];
        }
        return *this;
    }

    void randomize() {
        for (int i = 0; i < INPUT_SIZE; i++)
            for (int j = 0; j < HIDDEN_SIZE; j++)
                w_ih[i][j] = rnd();
        for (int j = 0; j < HIDDEN_SIZE; j++) {
            b_h[j] = rnd();
            for (int k = 0; k < OUTPUT_SIZE; k++)
                w_ho[j][k] = rnd();
        }
        for (int k = 0; k < OUTPUT_SIZE; k++)
            b_o[k] = rnd();
    }

    double rnd() { return (double)rand() / RAND_MAX * 2.0 - 1.0; }

    double relu(double x) { return x > 0 ? x : 0.0; }
    double sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

    // Retorna true si debe aletear
    bool should_flap(double inputs[INPUT_SIZE]) {
        double hidden[HIDDEN_SIZE];
        for (int j = 0; j < HIDDEN_SIZE; j++) {
            hidden[j] = b_h[j];
            for (int i = 0; i < INPUT_SIZE; i++)
                hidden[j] += inputs[i] * w_ih[i][j];
            hidden[j] = relu(hidden[j]);
        }
        double out = b_o[0];
        for (int j = 0; j < HIDDEN_SIZE; j++)
            out += hidden[j] * w_ho[j][0];
        return sigmoid(out) > 0.5;
    }

    void mutate(double rate, double strength) {
        auto mutate_val = [&](double& v) {
            if ((double)rand() / RAND_MAX < rate) {
                if ((double)rand() / RAND_MAX < MUTATION_METHOD_PROB) {
                    v += ((double)rand() / RAND_MAX * 2.0 - 1.0) * strength;
                    v = std::max(-3.0, std::min(3.0, v));
                } else {
                    v = (double)rand() / RAND_MAX * (PARAM_B - PARAM_A) + PARAM_A;
                }
            }
        };
        for (int i = 0; i < INPUT_SIZE;  i++)
            for (int j = 0; j < HIDDEN_SIZE; j++)
                mutate_val(w_ih[i][j]);
        for (int j = 0; j < HIDDEN_SIZE; j++) {
            mutate_val(b_h[j]);
            for (int k = 0; k < OUTPUT_SIZE; k++)
                mutate_val(w_ho[j][k]);
        }
        for (int k = 0; k < OUTPUT_SIZE; k++)
            mutate_val(b_o[k]);
    }

    void save(const std::string& filename) {
        std::ofstream f(filename);
        for (int i = 0; i < INPUT_SIZE; i++)
            for (int j = 0; j < HIDDEN_SIZE; j++)
                f << w_ih[i][j] << " ";
        f << "\n";
        for (int j = 0; j < HIDDEN_SIZE; j++)
            f << b_h[j] << " ";
        f << "\n";
        for (int j = 0; j < HIDDEN_SIZE; j++)
            for (int k = 0; k < OUTPUT_SIZE; k++)
                f << w_ho[j][k] << " ";
        f << "\n";
        for (int k = 0; k < OUTPUT_SIZE; k++)
            f << b_o[k] << " ";
        f << "\n";
        f.close();
    }

    void load(const std::string& filename) {
        std::ifstream f(filename);
        for (int i = 0; i < INPUT_SIZE; i++)
            for (int j = 0; j < HIDDEN_SIZE; j++)
                f >> w_ih[i][j];
        for (int j = 0; j < HIDDEN_SIZE; j++)
            f >> b_h[j];
        for (int j = 0; j < HIDDEN_SIZE; j++)
            for (int k = 0; k < OUTPUT_SIZE; k++)
                f >> w_ho[j][k];
        for (int k = 0; k < OUTPUT_SIZE; k++)
            f >> b_o[k];
        f.close();
    }
};

// ============= TUBERÍA =============
struct Pipe {
    int x;
    int gap_y; // coordenada Y del centro del hueco
    bool scored; // si ya se contó el punto

    Pipe(int start_x) : x(start_x), scored(false) {
        // El hueco puede estar en cualquier parte con margen de 60px de bordes
        gap_y = 80 + rand() % (SCREEN_HEIGHT - 100 - PIPE_GAP - 60);
        gap_y += PIPE_GAP / 2; // gap_y = centro del hueco
    }

    int top_bottom() const { return gap_y - PIPE_GAP / 2; } // Y donde termina el tubo superior
    int bot_top() const { return gap_y + PIPE_GAP / 2; } // Y donde empieza el tubo inferior
    int right() const { return x + PIPE_WIDTH; }

    void update(double speed) { x -= (int)speed; }

    // Dibuja un tubo pixel-art
    void draw_pipe_segment(int px, int py, int pw, int ph) const {
        if (ph <= 0) return;
        // Cuerpo principal
        fl_color(PX_PIPE);
        fl_rectf(px + 3, py, pw - 6, ph);
        // Borde izquierdo oscuro
        fl_color(PX_PIPE_DARK);
        fl_rectf(px + 3, py, 4, ph);
        // Borde derecho claro
        fl_color(PX_PIPE_LIGHT);
        fl_rectf(px + pw - 7, py, 4, ph);
        // Highlight central tenue
        fl_color(fl_rgb_color(40, 190, 40));
        fl_rectf(px + pw/2 - 2, py, 4, ph);
    }

    void draw() const {
        int cap_h = 14; // alto de la "gorra" (borde ancho del tubo)
        int cap_ov = 6; // cuánto sobresale la gorra hacia los lados

        // ---- TUBO SUPERIOR ----
        int top_h = top_bottom(); // altura del tubo superior
        if (top_h > cap_h) {
            draw_pipe_segment(x, 0, PIPE_WIDTH, top_h - cap_h);
        }
        // Gorra superior (borde inferior del tubo de arriba)
        fl_color(PX_PIPE_CAP);
        fl_rectf(x - cap_ov, top_h - cap_h, PIPE_WIDTH + 2 * cap_ov, cap_h);
        fl_color(PX_PIPE_DARK);
        fl_rectf(x - cap_ov, top_h - cap_h, 4, cap_h);
        fl_color(PX_PIPE_LIGHT);
        fl_rectf(x + PIPE_WIDTH + cap_ov - 4, top_h - cap_h, 4, cap_h);
        // Línea de brillo gorra
        fl_color(fl_rgb_color(100, 230, 100));
        fl_line_style(FL_SOLID, 1);
        fl_line(x - cap_ov + 5, top_h - cap_h + 2,
                x + PIPE_WIDTH + cap_ov - 5, top_h - cap_h + 2);
        fl_line_style(0);

        // ---- TUBO INFERIOR ----
        int bot_start = bot_top();
        int bot_h = SCREEN_HEIGHT - bot_start;
        // Gorra inferior (borde superior del tubo de abajo)
        fl_color(PX_PIPE_CAP);
        fl_rectf(x - cap_ov, bot_start, PIPE_WIDTH + 2 * cap_ov, cap_h);
        fl_color(PX_PIPE_DARK);
        fl_rectf(x - cap_ov, bot_start, 4, cap_h);
        fl_color(PX_PIPE_LIGHT);
        fl_rectf(x + PIPE_WIDTH + cap_ov - 4, bot_start, 4, cap_h);
        fl_color(fl_rgb_color(100, 230, 100));
        fl_line_style(FL_SOLID, 1);
        fl_line(x - cap_ov + 5, bot_start + 2,
                x + PIPE_WIDTH + cap_ov - 5, bot_start + 2);
        fl_line_style(0);
        if (bot_h - cap_h > 0)
            draw_pipe_segment(x, bot_start + cap_h, PIPE_WIDTH, bot_h - cap_h);
    }
};

// ============= PÁJARO =============
class Bird {
public:
    double y;
    double vy;
    bool alive;
    int score; // tuberías pasadas
    int frames_alive; // para ranking cuando score igual
    NeuralNetwork* brain;

    // Animación ala
    double wing_phase;
    bool wing_up;

    Bird(NeuralNetwork* nn)
        : y(SCREEN_HEIGHT / 2.0), vy(0), alive(true), score(0),
          frames_alive(0), brain(nn), wing_phase(0), wing_up(false) {}

    void flap() {
        vy = FLAP_POWER;
    }

    void update() {
        if (!alive) return;
        vy += GRAVITY;
        if (vy > MAX_FALL_VEL) vy = MAX_FALL_VEL;
        y += vy;
        frames_alive++;
        // Animación ala
        wing_phase += 0.25;
        if (wing_phase >= 1.0) { wing_phase = 0; wing_up = !wing_up; }
    }

    // Dibuja el pájaro pixel-art (cuadraditos) ¡Mejorar formas o usar PNG
    void draw(bool is_best = false) const {
        int cx = BIRD_X;
        int cy = (int)y;
        int s  = BIRD_SIZE;

        Fl_Color body_col = alive ? PX_BIRD : PX_BIRD_DEAD;
        Fl_Color wing_col = alive ? PX_BIRD_WING : fl_rgb_color(90,90,90);

        // Cuerpo principal (cuadrado con esquinas recortadas estilo pixel)
        fl_color(body_col);
        fl_rectf(cx - s/2 + 2, cy - s/2, s - 4, s); // franja central
        fl_rectf(cx - s/2, cy - s/2 + 2, s, s - 4); // + añade esquinas
        // Corte de esquinas (fondo)
        // Nota: No es necesario con FLTK; el doble rectf da efecto cuasi-octágono

        // Ala
        fl_color(wing_col);
        if (wing_up) {
            // Ala arriba: pequeño rectángulo encima
            fl_rectf(cx - s/2, cy - s/2 - 4, s/2 + 2, 5);
        } else {
            // Ala abajo: pequeño rectángulo debajo
            fl_rectf(cx - s/2, cy + s/2 - 1, s/2 + 2, 5);
        }

        // Ojo blanco
        fl_color(PX_BIRD_EYE);
        fl_rectf(cx + s/2 - 8, cy - s/2 + 3, 7, 7);
        // Pupila
        fl_color(PX_BIRD_PUPIL);
        fl_rectf(cx + s/2 - 6, cy - s/2 + 5, 4, 4);
        // Reflejo del ojo
        fl_color(fl_rgb_color(255,255,255));
        fl_rectf(cx + s/2 - 5, cy - s/2 + 4, 2, 2);

        // Pico
        fl_color(PX_BIRD_BEAK);
        fl_rectf(cx + s/2 - 2, cy - s/2 + 8, 6, 4);
        fl_rectf(cx + s/2 - 2, cy - s/2 + 12, 6, 3);

        // Borde superior (brillo)
        fl_color(fl_rgb_color(255, 240, 100));
        fl_line_style(FL_SOLID, 1);
        fl_line(cx - s/2 + 2, cy - s/2, cx + s/2 - 2, cy - s/2);
        fl_line_style(0);

        // Corona si es el mejor vivo
        if (is_best && alive) {
            fl_color(PX_ACCENT);
            fl_rectf(cx - 2, cy - s/2 - 8, 4, 6);
            fl_rectf(cx - 6, cy - s/2 - 6, 4, 4);
            fl_rectf(cx + 2, cy - s/2 - 6, 4, 4);
        }
    }

    int top() const { return (int)y - BIRD_SIZE / 2 + 2; }
    int bottom() const { return (int)y + BIRD_SIZE / 2 - 2; }
};

// ============= VENTANA DEL JUEGO =============
class GameWindow : public Fl_Double_Window {
private:
    std::vector<Bird*> birds;
    std::vector<NeuralNetwork*> population;
    std::vector<Pipe*> pipes;

    double speed;
    double max_speed;
    int generation;
    int alive_count;
    int    generation_best_score;
    std::vector<int> score_history;

    // Para animar el fondo (scroll del suelo)
    int ground_offset;

    // ─── GRÁFICO DE APRENDIZAJE ───
    void draw_graph() {
        int gx = w() - GRAPH_WIDTH - GRAPH_MARGIN;
        int gy = GRAPH_MARGIN + 45; // debajo del HUD

        // Sombra
        fl_color(fl_rgb_color(0, 80, 120));
        fl_rectf(gx + 3, gy + 3, GRAPH_WIDTH, GRAPH_HEIGHT);
        // Panel
        fl_color(PX_BG_MID);
        fl_rectf(gx, gy, GRAPH_WIDTH, GRAPH_HEIGHT);
        // Borde
        fl_color(PX_PANEL_BORDER);
        fl_line_style(FL_SOLID, 2);
        fl_rect(gx, gy, GRAPH_WIDTH, GRAPH_HEIGHT);
        fl_line_style(0);
        // Bisel interior
        fl_color(fl_rgb_color(0, 40, 80));
        fl_line(gx + 2, gy + 2, gx + GRAPH_WIDTH - 3, gy + 2);
        fl_line(gx + 2, gy + 2, gx + 2, gy + GRAPH_HEIGHT - 3);

        fl_color(PX_ACCENT);
        fl_font(FL_COURIER_BOLD, 11);
        fl_draw("[ Curva de aprendizaje ]", gx + 8, gy + 15);

        if (score_history.empty()) {
            fl_color(PX_TEXT_DIM);
            fl_font(FL_COURIER, 10);
            fl_draw("Esperando...", gx + 70, gy + GRAPH_HEIGHT / 2 + 5);
            return;
        }

        int max_sc = *std::max_element(score_history.begin(), score_history.end());
        if (max_sc == 0) max_sc = 1;

        int px = gx + GRAPH_PADDING;
        int py = gy + GRAPH_PADDING + 10;
        int pw = GRAPH_WIDTH - 2 * GRAPH_PADDING;
        int ph = GRAPH_HEIGHT - 2 * GRAPH_PADDING - 20;

        // Cuadrícula punteada
        fl_color(PX_GRID);
        for (int i = 0; i <= 4; i++) {
            int row = py + (ph * i) / 4;
            for (int col = px; col < px + pw; col += 6) fl_line(col, row, col + 3, row);
        }
        for (int i = 0; i <= 4; i++) {
            int col = px + (pw * i) / 4;
            for (int row = py; row < py + ph; row += 6) fl_line(col, row, col, row + 3);
        }

        // Curva
        int pts = std::min((int)score_history.size(), pw / 2);
        int si  = std::max(0, (int)score_history.size() - pts);

        // Sombra curva
        fl_color(fl_rgb_color(0, 80, 40));
        fl_line_style(FL_SOLID, 2);
        for (int i = si; i < (int)score_history.size() - 1; i++) {
            int x1 = px + ((i - si) * pw) / pts;
            int y1 = py + ph - (score_history[i] * ph) / max_sc;
            int x2 = px + ((i + 1 - si) * pw) / pts;
            int y2 = py + ph - (score_history[i + 1] * ph) / max_sc;
            fl_line(x1 + 1, y1 + 1, x2 + 1, y2 + 1);
        }

        // Curva verde neón
        fl_color(PX_GREEN_NEON);
        fl_line_style(FL_SOLID, 2);
        for (int i = si; i < (int)score_history.size() - 1; i++) {
            int x1 = px + ((i - si) * pw) / pts;
            int y1 = py + ph - (score_history[i] * ph) / max_sc;
            int x2 = px + ((i + 1 - si) * pw) / pts;
            int y2 = py + ph - (score_history[i + 1] * ph) / max_sc;
            fl_line(x1, y1, x2, y2);
        }
        fl_line_style(0);

        // Punto último
        int li = (int)score_history.size() - 1 - si;
        int lx = px + (li * pw) / pts;
        int ly = py + ph - (score_history.back() * ph) / max_sc;
        fl_color(PX_ACCENT);
        fl_rectf(lx - 2, ly - 2, 5, 5);

        // Etiquetas
        fl_color(PX_TEXT_DIM);
        fl_font(FL_COURIER, 9);
        char lbl[50];
        sprintf(lbl, "MAX:%d", max_sc);
        fl_draw(lbl, gx + 5, gy + GRAPH_HEIGHT - 18);
        fl_color(PX_ACCENT2);
        sprintf(lbl, "GEN:%d", generation);
        fl_draw(lbl, gx + GRAPH_WIDTH - 55, gy + GRAPH_HEIGHT - 18);
    }

    // ---- FONDO PIXEL-ART ----
    void draw_background() {
        // Cielo nocturno con degradado de bandas
        int bands = 8;
        for (int i = 0; i < bands; i++) {
            int r = 15 + i * 2;
            int g = 10 + i;
            int b = 40 + i * 5;
            fl_color(fl_rgb_color(r, g, b));
            fl_rectf(0, i * (SCREEN_HEIGHT / bands), w(), SCREEN_HEIGHT / bands + 1);
        }

        // Estrellas pixel (posiciones fijas)
        fl_color(PX_STAR);
        static const int star_pos[][2] = {
            {50,20},{140,60},{300,15},{410,45},{530,10},{680,65},{740,35},
            {90,90},{360,80},{610,25},{45,130},{210,110},{490,100},{720,120},
            {170,40},{555,75},{80,155},{330,130},{640,50}
        };
        for (auto& s : star_pos) fl_rectf(s[0], s[1], 2, 2);
        // Estrellas brillantes
        fl_color(fl_rgb_color(230, 200, 255));
        static const int bright_stars[][2] = {{200,35},{450,20},{620,70},{100,50}};
        for (auto& s : bright_stars) fl_rectf(s[0], s[1], 3, 3);

        // Luna pixel-art (esquina superior derecha, antes del gráfico)
        int mx = w() - GRAPH_WIDTH - GRAPH_MARGIN - 60;
        int my = 50;
        fl_color(fl_rgb_color(240, 240, 200));
        fl_rectf(mx, my, 16, 16);
        fl_rectf(mx - 4, my + 4, 24, 8);
        fl_rectf(mx + 4, my - 4, 8, 24);
        // Sombra luna (cráter)
        fl_color(fl_rgb_color(200, 200, 150));
        fl_rectf(mx + 6, my + 6, 4, 4);
        fl_rectf(mx + 2, my + 2, 3, 3);
    }

    // ---- SUELO ----
    void draw_ground() {
        int ground_y = SCREEN_HEIGHT - 40;

        // Banda de tierra oscura
        fl_color(PX_GROUND_BASE);
        fl_rectf(0, ground_y + 8, w(), SCREEN_HEIGHT - ground_y - 8);

        // Franja de hierba con scroll
        fl_color(PX_GROUND_TOP);
        fl_rectf(0, ground_y, w(), 8);

        // Textura scroll: briznas de hierba pixel
        fl_color(fl_rgb_color(60, 200, 60));
        for (int gx = (-ground_offset % 20); gx < w(); gx += 20) {
            fl_rectf(gx, ground_y - 3, 2, 4);
            fl_rectf(gx + 6, ground_y - 2, 2, 3);
            fl_rectf(gx + 13,ground_y - 4, 2, 5);
        }

        // Detalle inferior
        fl_color(fl_rgb_color(20, 60, 20));
        fl_rectf(0, ground_y + 8, w(), 3);

        // Punticos animados de textura tierra
        fl_color(fl_rgb_color(40, 100, 40));
        for (int gx = (-ground_offset % 30 + 5); gx < w(); gx += 30)
            fl_rectf(gx, ground_y + 12, 4, 2);
    }

    // ---- HUD ----
    void draw_hud() {
        // Barra superior
        fl_color(fl_rgb_color(6, 10, 30));
        fl_rectf(0, 0, w(), 38);
        fl_color(PX_ACCENT);
        fl_line_style(FL_SOLID, 1);
        fl_line(0, 38, w(), 38);
        fl_line_style(0);

        // Mejor score actual
        int best_sc = 0;
        for (auto b : birds) if (b->score > best_sc) best_sc = b->score;

        char info[200];
        fl_font(FL_COURIER_BOLD, 13);

        fl_color(PX_ACCENT);
        sprintf(info, "GEN:%d", generation);
        fl_draw(info, 10, 26);

        fl_color(PX_ACCENT2);
        sprintf(info, "| VIVOS:%d/%d", alive_count, POPULATION_SIZE);
        fl_draw(info, 85, 26);

        fl_color(PX_GREEN_NEON);
        sprintf(info, "| PIPES:%d", best_sc);
        fl_draw(info, 260, 26);

        fl_color(fl_rgb_color(255, 200, 0));
        sprintf(info, "| REC:%d", generation_best_score);
        fl_draw(info, 370, 26);

        fl_color(PX_TEXT_DIM);
        sprintf(info, "| VEL:%.1f", speed);
        fl_draw(info, 485, 26);

        // Barra inferior
        fl_color(fl_rgb_color(6, 10, 30));
        fl_rectf(0, h() - 28, w(), 28);
        fl_color(PX_ACCENT2);
        fl_line_style(FL_SOLID, 1);
        fl_line(0, h() - 28, w(), h() - 28);
        fl_line_style(0);
        fl_color(PX_TEXT_DIM);
        fl_font(FL_COURIER, 11);
        fl_draw("[ T ]  TERMINAR Y GUARDAR GRAFICO", 10, h() - 10);
        // Indicador parpadeante
        fl_color(PX_GREEN_NEON);
        fl_rectf(w() - 20, h() - 22, 10, 10);
    }

public:
    GameWindow(int W, int H, const char* title)
        : Fl_Double_Window(W, H, title),
          speed(3.0), max_speed(8.0),
          generation(1), alive_count(POPULATION_SIZE),
          generation_best_score(0), ground_offset(0) {

        // Intentar cargar mejor modelo
        NeuralNetwork* best_model = nullptr;
        std::ifstream check("./Best Network/best_network.txt");
        if (check.good()) {
            check.close();
            best_model = new NeuralNetwork();
            best_model->load("./Best Network/best_network.txt");
            printf("Modelo guardado encontrado. Continuando entrenamiento.\n\n");
        } else {
            printf("Iniciando entrenamiento desde cero.\n\n");
        }

        // Crear población
        for (int i = 0; i < POPULATION_SIZE; i++) {
            NeuralNetwork* nn = new NeuralNetwork();
            if (best_model) {
                if (i == 0) {
                    *nn = *best_model;
                } else if (i < POPULATION_SIZE / 3) {
                    *nn = *best_model;
                    nn->mutate(0.1, 0.3);
                } else if (i < 2 * POPULATION_SIZE / 3) {
                    *nn = *best_model;
                    nn->mutate(0.2, 0.5);
                }
            }
            population.push_back(nn);
            birds.push_back(new Bird(nn));
        }
        if (best_model) delete best_model;

        // Primera tubería
        pipes.push_back(new Pipe(SCREEN_WIDTH + 100));

        Fl::add_timeout(1.0 / FPS, timer_cb, this);
    }

    int handle(int event) override {
        if (event == FL_KEYDOWN) {
            if (Fl::event_key() == 't' || Fl::event_key() == 'T') {
                std::cout << "\n=== TERMINANDO ENTRENAMIENTO ===" << std::endl;
                global_score_history = score_history;
                save_performance_graph();
                hide();
                return 1;
            }
        }
        return Fl_Double_Window::handle(event);
    }

    void draw() override {
        draw_background();

        // Dibujar tuberías (detrás de pájaros)
        for (auto p : pipes) p->draw();

        // Dibujar todos los pájaros (los muertos con transparencia simulada)
        // Primero los muertos (gris, sin corona)
        int best_idx = -1;
        int best_sc = -1;
        for (int i = 0; i < (int)birds.size(); i++) {
            if (birds[i]->alive && birds[i]->score > best_sc) {
                best_sc = birds[i]->score;
                best_idx = i;
            }
        }
        // Dibujar pájaros vivos (todos menos el mejor)
        for (int i = 0; i < (int)birds.size(); i++) {
            if (!birds[i]->alive) continue;
            if (i == best_idx) continue;
            // Pintar con opacidad reducida (simulamos con color atenuado
            // sobreescribiendo el color del cuerpo; FLTK no tiene alpha real)
            birds[i]->draw(false);
        }
        // El mejor encima con corona
        if (best_idx >= 0) birds[best_idx]->draw(true);

        draw_ground();
        draw_graph();
        draw_hud();
    }

    void update_game() {
        if (alive_count == 0) {
            next_generation();
            return;
        }

        ground_offset += (int)speed;

        // Tubería más cercana por delante del pájaro
        Pipe* nearest = nullptr;
        for (auto p : pipes) {
            if (p->right() > BIRD_X - BIRD_SIZE / 2) {
                if (!nearest || p->x < nearest->x)
                    nearest = p;
            }
        }

        // Actualizar cada pájaro vivo
        for (int i = 0; i < (int)birds.size(); i++) {
            Bird* b = birds[i];
            if (!b->alive) continue;

            // Inputs para la red
            double inputs[NeuralNetwork::INPUT_SIZE] = {0};
            if (nearest) {
                inputs[0] = (double)(nearest->x - BIRD_X) / SCREEN_WIDTH; // dist X tubería
                inputs[1] = (double)(nearest->gap_y - b->y) / SCREEN_HEIGHT; // dist Y al centro del hueco
                inputs[2] = b->vy / MAX_FALL_VEL; // velocidad vertical normalizada
                inputs[3] = b->y  / SCREEN_HEIGHT; // posición Y del pájaro
                inputs[4] = (double)PIPE_GAP / SCREEN_HEIGHT; // tamaño del hueco (fijo, info extra)
            } else {
                inputs[0] = 1.0;
                inputs[1] = 0.0;
                inputs[2] = b->vy / MAX_FALL_VEL;
                inputs[3] = b->y  / SCREEN_HEIGHT;
                inputs[4] = (double)PIPE_GAP / SCREEN_HEIGHT;
            }

            if (b->brain->should_flap(inputs))
                b->flap();

            b->update();

            // Colisión con suelo / techo
            if (b->bottom() >= SCREEN_HEIGHT - 40 || b->top() <= 0) {
                b->alive = false;
                alive_count--;
                continue;
            }

            // Colisión con tuberías
            for (auto p : pipes) {
                bool in_x = (BIRD_X + BIRD_SIZE / 2 - 2 > p->x) &&
                            (BIRD_X - BIRD_SIZE / 2 + 2 < p->right());
                if (!in_x) continue;
                bool in_gap = (b->top()    > p->top_bottom()) &&
                              (b->bottom() < p->bot_top());
                if (!in_gap) {
                    b->alive = false;
                    alive_count--;
                    break;
                }
            }

            // Puntaje: pasar tubería
            for (auto p : pipes) {
                if (!p->scored && p->right() < BIRD_X - BIRD_SIZE / 2) {
                    p->scored = true;
                    b->score++;
                }
            }
        }

        // Actualizar tuberías
        for (int i = (int)pipes.size() - 1; i >= 0; i--) {
            pipes[i]->update(speed);
            if (pipes[i]->right() < 0) {
                delete pipes[i];
                pipes.erase(pipes.begin() + i);
            }
        }

        // Generar nuevas tuberías
        if (pipes.empty() || pipes.back()->x < SCREEN_WIDTH - PIPE_SPACING)
            pipes.push_back(new Pipe(SCREEN_WIDTH + 20));

        // Incrementar velocidad
        if (speed < max_speed) speed += 0.0005;

        redraw();
    }

    void next_generation() {
        // Rankear por score, luego por frames_alive
        std::vector<std::pair<std::pair<int,int>, int>> ranks;
        for (int i = 0; i < (int)birds.size(); i++)
            ranks.push_back({{birds[i]->score, birds[i]->frames_alive}, i});

        // Lambda con tipos explícitos para C++11
        std::sort(ranks.begin(), ranks.end(),
            [](const std::pair<std::pair<int,int>, int>& a,
               const std::pair<std::pair<int,int>, int>& b) {
                return a.first > b.first; // mayor score primero
            });

        int best_idx = ranks[0].second;
        generation_best_score = std::max(generation_best_score, birds[best_idx]->score);
        score_history.push_back(birds[best_idx]->score);
        population[best_idx]->save("./Best Network/best_network.txt");

        printf("Generación %d - Mejor: %d pipes\n", generation, birds[best_idx]->score);

        // Nueva población
        std::vector<NeuralNetwork*> new_pop;
        NeuralNetwork* best_brain = population[best_idx];
        int div_count = (int)(POPULATION_SIZE * POPULATION_DIVERSITY);

        // Élite sin cambios
        new_pop.push_back(new NeuralNetwork(*best_brain));
        // Clones mutados del mejor
        for (int i = 1; i < POPULATION_SIZE - div_count; i++) {
            NeuralNetwork* clone = new NeuralNetwork(*best_brain);
            clone->mutate(MUTATION_RATE, MUTATION_STRENGTH);
            new_pop.push_back(clone);
        }
        // Individuos aleatorios (diversidad)
        for (int i = 0; i < div_count; i++) {
            NeuralNetwork* rnd_nn = new NeuralNetwork();
            rnd_nn->randomize();
            new_pop.push_back(rnd_nn);
        }

        // Limpiar
        for (auto nn : population) delete nn;
        for (auto b : birds) delete b;
        for (auto p : pipes) delete p;
        population.clear();
        birds.clear();
        pipes.clear();

        // Asignar
        population = new_pop;
        for (auto nn : population)
            birds.push_back(new Bird(nn));

        pipes.push_back(new Pipe(SCREEN_WIDTH + 100));

        speed = 3.0;
        generation++;
        alive_count = POPULATION_SIZE;
    }

    static void timer_cb(void* ud) {
        GameWindow* g = static_cast<GameWindow*>(ud);
        g->update_game();
        Fl::repeat_timeout(1.0 / FPS, timer_cb, ud);
    }

    ~GameWindow() {
        for (auto nn : population) delete nn;
        for (auto b : birds) delete b;
        for (auto p : pipes) delete p;
    }
};

// ============= MAIN =============
int main() {
    srand(63);

    GameWindow* window = new GameWindow(SCREEN_WIDTH, SCREEN_HEIGHT,
                                        "Flappy Bird - Entrenamiento IA");
    window->end();
    window->show();

    return Fl::run();
}
