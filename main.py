import argparse

from src.extraction import cargar_datos, actualizar_datos

from src.cleaning import (
    auditar_datos,
    limpiar_fixtures,
    limpiar_players,
    limpiar_standings,
    validar_relaciones,
    crear_teams,
    integrar_historico_primera,
    integrar_historico_segunda,
    integrar_temporada_actual,
    validar_modelo_final
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--actualizar",
        action="store_true",
        help="Descargar los datos actualizados de LaLiga"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("LALIGA ANALYTICS & PREDICTIONS 2026/27")
    print("=" * 60)

    # FASE 1: ACTUALIZACION

    if args.actualizar:

        print("\n--- ACTUALIZACION DE DATOS ---\n")

        actualizar_datos()

    # FASE 2: EXTRACCION

    print("\n--- EXTRACCION DE DATOS ---\n")

    datos = cargar_datos()

    print(f"\nTotal de datasets cargados: {len(datos)}/10")

    if len(datos) != 10:

        print("Error: faltan datasets por cargar")
        return

    # FASE 3: AUDITORIA

    auditoria = auditar_datos(datos)

    # FASE 4: LIMPIEZA

    fixtures_clean = limpiar_fixtures(datos["fixtures"])

    players_clean = limpiar_players(datos["players"])

    standings_clean = limpiar_standings(datos["standings"])

    # FASE 5: VALIDACION DE RELACIONES

    validar_relaciones(
        fixtures_clean,
        players_clean,
        standings_clean
    )

    # FASE 6: NORMALIZACION DE EQUIPOS

    teams, aliases = crear_teams(
        datos,
        standings_clean
    )

    # FASE 7: HISTORICO DE PRIMERA

    historical_primera = integrar_historico_primera(
        datos,
        teams
    )

    # FASE 8: HISTORICO DE SEGUNDA

    historical_segunda = integrar_historico_segunda(
        datos,
        teams
    )

    # FASE 9: INTEGRACION TEMPORADA ACTUAL

    matches_current, players_clean, standings_clean = (
        integrar_temporada_actual(
            fixtures_clean,
            datos["sp1"],
            players_clean,
            standings_clean,
            teams
        )
    )

    # FASE 10: VALIDACION FINAL

    standings_calculated = validar_modelo_final(
        teams,
        matches_current,
        players_clean,
        standings_clean,
        historical_primera,
        historical_segunda
    )

    print("\n--- PROCESO FINALIZADO ---")


if __name__ == "__main__":
    main()
