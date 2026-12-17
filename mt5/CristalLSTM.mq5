//+------------------------------------------------------------------+
//| CristalLSTM.mq5                                                  |
//| Muestra en el grafico la senal que calcula indicador_lstm.py.    |
//| Solo muestra informacion: no abre ni cierra operaciones.         |
//+------------------------------------------------------------------+
#property copyright "Indicador LSTM"
#property version   "1.00"
#property description "Tarjeta con la probabilidad de subida o bajada que calcula indicador_lstm.py."
#property description "Uso educativo. No es asesoria financiera ni opera por ti."
#property indicator_chart_window
#property indicator_buffers 0
#property indicator_plots   0

#include <Canvas\Canvas.mqh>

input ENUM_BASE_CORNER InpEsquina   = CORNER_RIGHT_UPPER; // Esquina del grafico
input int              InpX         = 20;                 // Distancia horizontal (px)
input int              InpY         = 40;                 // Distancia vertical (px)
input bool             InpAlertas   = false;              // Avisar cuando haya senal
input double           InpConfianza = 60.0;               // Confianza minima del aviso (%)

#define ANCHO  330
#define ALTO   216
#define RADIO  20.0
#define NOMBRE "CristalLSTM_tarjeta"

struct Senal
  {
   bool              existe;
   long              vela;
   double            prob;
   int               horizonte;
   double            acierto;
   double            base;
   bool              ventaja;
   double            aciertoBanda;
  };

CCanvas g_lienzo;
bool    g_creado = false;
string  g_firma  = "";
long    g_avisada = 0;

//+------------------------------------------------------------------+
int OnInit()
  {
   if(!g_lienzo.CreateBitmapLabel(NOMBRE, InpX, InpY, ANCHO, ALTO, COLOR_FORMAT_ARGB_NORMALIZE))
     {
      Print("CristalLSTM: no se pudo crear la tarjeta. Error ", GetLastError());
      return(INIT_FAILED);
     }
   g_creado = true;
   ENUM_ANCHOR_POINT ancla = ANCHOR_LEFT_UPPER;
   if(InpEsquina == CORNER_RIGHT_UPPER)
      ancla = ANCHOR_RIGHT_UPPER;
   if(InpEsquina == CORNER_LEFT_LOWER)
      ancla = ANCHOR_LEFT_LOWER;
   if(InpEsquina == CORNER_RIGHT_LOWER)
      ancla = ANCHOR_RIGHT_LOWER;
   ObjectSetInteger(0, NOMBRE, OBJPROP_CORNER, InpEsquina);
   ObjectSetInteger(0, NOMBRE, OBJPROP_ANCHOR, ancla);
   ObjectSetInteger(0, NOMBRE, OBJPROP_SELECTABLE, false);
   ObjectSetInteger(0, NOMBRE, OBJPROP_HIDDEN, true);
   g_firma = "";
   EventSetTimer(2);
   Actualizar();
   return(INIT_SUCCEEDED);
  }
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
  {
   EventKillTimer();
   if(g_creado)
      g_lienzo.Destroy();
   g_creado = false;
   ChartRedraw();
  }
//+------------------------------------------------------------------+
void OnTimer()
  {
   Actualizar();
  }
//+------------------------------------------------------------------+
int OnCalculate(const int rates_total, const int prev_calculated, const datetime &time[],
                const double &open[], const double &high[], const double &low[],
                const double &close[], const long &tick_volume[], const long &volume[],
                const int &spread[])
  {
   return(rates_total);
  }
//+------------------------------------------------------------------+
//| Mismo nombre que escribe Python: cristal_XAUUSD_M15.txt          |
//+------------------------------------------------------------------+
string NombreArchivo()
  {
   string s = _Symbol;
   for(int i = 0; i < StringLen(s); i++)
     {
      ushort c = StringGetCharacter(s, i);
      bool ok = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
      if(!ok)
         StringSetCharacter(s, i, '_');
     }
   return("cristal_" + s + "_" + Marco() + ".txt");
  }
//+------------------------------------------------------------------+
string Marco()
  {
   return(StringSubstr(EnumToString((ENUM_TIMEFRAMES)Period()), 7));
  }
//+------------------------------------------------------------------+
bool Leer(Senal &s)
  {
   s.existe = false;
   s.vela = 0;
   s.prob = 0.5;
   s.horizonte = 0;
   s.acierto = 0;
   s.base = 0;
   s.ventaja = false;
   s.aciertoBanda = -1;
   string archivo = NombreArchivo();
   if(!FileIsExist(archivo, FILE_COMMON))
      return(true);
   int f = FileOpen(archivo, FILE_READ | FILE_TXT | FILE_ANSI | FILE_COMMON | FILE_SHARE_READ | FILE_SHARE_WRITE);
   if(f == INVALID_HANDLE)
      return(false); // Python lo esta escribiendo: se reintenta en 2 segundos
   int campos = 0;
   while(!FileIsEnding(f))
     {
      string linea = FileReadString(f);
      int p = StringFind(linea, "=");
      if(p < 1)
         continue;
      string k = StringSubstr(linea, 0, p);
      string v = StringSubstr(linea, p + 1);
      campos++;
      if(k == "vela")
         s.vela = StringToInteger(v);
      else if(k == "prob")
         s.prob = StringToDouble(v);
      else if(k == "horizonte")
         s.horizonte = (int)StringToInteger(v);
      else if(k == "acierto")
         s.acierto = StringToDouble(v);
      else if(k == "base")
         s.base = StringToDouble(v);
      else if(k == "ventaja")
         s.ventaja = (StringToInteger(v) == 1);
      else if(k == "acierto_banda")
         s.aciertoBanda = StringToDouble(v);
     }
   FileClose(f);
   s.existe = (campos >= 7);
   return(s.existe);
  }
//+------------------------------------------------------------------+
void Actualizar()
  {
   Senal s;
   if(!g_creado || !Leer(s))
      return;
   long ultima = (long)iTime(_Symbol, _Period, 1);
   long previa = (long)iTime(_Symbol, _Period, 2);
   if(ultima == 0)
      return; // el grafico aun esta cargando
   // 0 = sin datos, 1 = vigente, 2 = calculando la vela nueva, 3 = vencida
   int estado = 3;
   if(!s.existe)
      estado = 0;
   else if(s.vela == ultima)
      estado = 1;
   else if(s.vela == previa && TimeCurrent() - iTime(_Symbol, _Period, 0) < 60)
      estado = 2;
   string firma = IntegerToString(estado) + "|" + IntegerToString(s.vela) + "|" +
                  DoubleToString(s.prob, 4) + "|" + DoubleToString(s.acierto, 4);
   if(firma == g_firma)
      return;
   g_firma = firma;
   Dibujar(s, estado);
   double conf = 100.0 * MathMax(s.prob, 1.0 - s.prob);
   if(InpAlertas && estado == 1 && s.ventaja && conf >= InpConfianza && s.vela != g_avisada)
     {
      g_avisada = s.vela;
      Alert(_Symbol, " ", Marco(), ": ", (s.prob >= 0.5 ? "SUBE " : "BAJA "), Pct(conf),
            " en ", s.horizonte, " velas");
     }
  }
//+------------------------------------------------------------------+
string Pct(const double v)
  {
   string t = DoubleToString(v, 1) + " %";
   StringReplace(t, ".", ",");
   return(t);
  }
//+------------------------------------------------------------------+
uint Mezcla(const uint r1, const uint g1, const uint b1, const uint r2, const uint g2, const uint b2,
            double t, const uint alfa)
  {
   t = MathMax(0.0, MathMin(1.0, t));
   uint r = (uint)(r1 + ((double)r2 - (double)r1) * t);
   uint g = (uint)(g1 + ((double)g2 - (double)g1) * t);
   uint b = (uint)(b1 + ((double)b2 - (double)b1) * t);
   return((alfa << 24) | (r << 16) | (g << 8) | b);
  }
//+------------------------------------------------------------------+
//| Placa de vidrio: esquinas redondas, reflejos en diagonal y canto |
//+------------------------------------------------------------------+
void Vidrio(const bool claro)
  {
   for(int y = 0; y < ALTO; y++)
      for(int x = 0; x < ANCHO; x++)
        {
         double dx = MathMax(MathAbs(x + 0.5 - ANCHO / 2.0) - (ANCHO / 2.0 - RADIO), 0.0);
         double dy = MathMax(MathAbs(y + 0.5 - ALTO / 2.0) - (ALTO / 2.0 - RADIO), 0.0);
         double dist = RADIO - MathSqrt(dx * dx + dy * dy); // distancia al borde, hacia dentro
         if(dist <= 0)
           {
            g_lienzo.PixelSet(x, y, 0);
            continue;
           }
         uint alfa = (uint)(236.0 * MathMin(dist, 1.0));
         double diag = x + 0.55 * y;
         uint c;
         if(claro)
            c = Mezcla(255, 255, 255, 222, 243, 248, diag / (ANCHO + 0.55 * ALTO), alfa);
         else
            c = Mezcla(238, 242, 244, 206, 215, 219, diag / (ANCHO + 0.55 * ALTO), alfa);
         if(claro && (diag < 92 || (diag > 262 && diag < 318)))
            c = Mezcla(255, 255, 255, 205, 236, 243, 0.55 + 0.3 * (double)y / ALTO, alfa);
         if(dist < 2.2)
            c = claro ? Mezcla(120, 205, 222, 0, 138, 156, diag / (ANCHO + 0.55 * ALTO), alfa)
                      : Mezcla(170, 182, 187, 130, 143, 149, (double)y / ALTO, alfa);
         else if(dist < 4.2)
            c = Mezcla(255, 255, 255, 235, 250, 253, (double)y / ALTO, alfa);
         g_lienzo.PixelSet(x, y, c);
        }
  }
//+------------------------------------------------------------------+
void Texto(const int x, const int y, const string t, const int tam, const uint col,
           const uint alin = TA_LEFT, const uint peso = FW_NORMAL)
  {
   g_lienzo.FontSet("Segoe UI", tam, peso);
   g_lienzo.TextOut(x, y, t, col, alin | TA_TOP);
  }
//+------------------------------------------------------------------+
void Dibujar(const Senal &s, const int estado)
  {
   const uint tinta  = 0xFF06262F;
   const uint suave  = 0xFF41636D;
   const uint gris   = 0xFF7C8E94;
   const bool fiable = (estado == 1 && s.ventaja);
   const uint sube   = fiable ? 0xFF008A9C : 0xFF8FA6AC;
   const uint baja   = fiable ? 0xFFCF3F66 : 0xFFB9A3AA;
   const int  m      = 22;

   g_lienzo.Erase(0);
   Vidrio(fiable);
   Texto(m, 14, _Symbol + "  " + Marco(), 17, tinta, TA_LEFT, FW_SEMIBOLD);

   if(estado == 0)
     {
      Texto(m, 66, "Esperando a Python", 26, tinta);
      Texto(m, 108, "Ejecuta iniciar.bat para este", 16, suave);
      Texto(m, 130, "mercado y esta temporalidad.", 16, suave);
      g_lienzo.Update();
      return;
     }

   bool alza = (s.prob >= 0.5);
   Texto(m, 42, (alza ? "Sube" : "Baja") + " en " + IntegerToString(s.horizonte) + " velas", 18, tinta);
   Texto(m - 2, 58, Pct(100.0 * MathMax(s.prob, 1.0 - s.prob)), 58, fiable ? tinta : gris, TA_LEFT, FW_LIGHT);

   int x2 = ANCHO - m;
   int corte = m + (int)MathRound((x2 - m) * s.prob);
   g_lienzo.FillRectangle(m, 126, corte - 1, 134, sube);
   g_lienzo.FillRectangle(corte + 1, 126, x2, 134, baja);
   Texto(m, 138, "Sube " + Pct(100.0 * s.prob), 15, suave);
   Texto(x2, 138, "Baja " + Pct(100.0 * (1.0 - s.prob)), 15, suave, TA_RIGHT);

   string l1, l2;
   if(estado == 3)
     {
      l1 = "Datos vencidos";
      l2 = "Python detenido o sin datos nuevos";
     }
   else if(estado == 2)
     {
      l1 = "Calculando la vela nueva...";
      l2 = "Estos datos son de la vela anterior";
     }
   else
     {
      l1 = s.ventaja ? "Supera a la referencia" : "Sin ventaja demostrable, no confiar";
      l2 = "Examen: " + Pct(100.0 * s.acierto) + " (base " + Pct(100.0 * s.base) + ")";
      if(s.aciertoBanda >= 0)
         l2 = "Acierto " + Pct(100.0 * s.acierto) + ", con esta confianza " + Pct(100.0 * s.aciertoBanda);
     }
   Texto(m, 164, l1, 16, tinta, TA_LEFT, FW_SEMIBOLD);
   Texto(m, 185, l2, 14, suave);
   g_lienzo.Update();
  }
//+------------------------------------------------------------------+
