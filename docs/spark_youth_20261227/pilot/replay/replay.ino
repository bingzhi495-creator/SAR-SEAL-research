// ESP32-S3 Arduino replay. Copy generated weights.h and diagnose.h next to this sketch.
// One line of 90 space-separated UCI values per window. No actuator connection.
#include "diagnose.h"
static char line[1536];
static size_t used = 0;
static bool overflow = false;
void setup() { Serial.begin(115200); }
void loop() {
  if (!Serial.available()) return;
  char c = Serial.read();
  if (c == '\r') return;
  if (c != '\n') {
    if (used < sizeof(line)-1) line[used++] = c;
    else overflow = true;
    return;
  }
  line[used] = '\0';
  used = 0;
  if (overflow) { overflow = false; Serial.println("ERR long"); return; }
  float x[90], y[4];
  char *s = line;
  for (int i=0; i<90; ++i) {
    char *end;
    x[i]=strtof(s, &end);
    if (end==s || (*end && *end!=' ' && *end!='\t')) { Serial.println("ERR parse"); return; }
    s=end;
  }
  while (*s==' ' || *s=='\t') ++s;
  if (*s) { Serial.println("ERR extra"); return; }
  unsigned long t=micros();
  int k=diagnose(x,y);
  unsigned long dt=micros()-t;
  if (k<0) { Serial.println("ERR value"); return; }
  Serial.printf("%d %.8g %.8g %.8g %.8g %lu\n",k,y[0],y[1],y[2],y[3],dt);
}
